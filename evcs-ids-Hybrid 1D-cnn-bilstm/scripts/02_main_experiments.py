"""Main study: 3 label setups x 4 evaluation modes = 12 CNN-BiLSTM experiments.

Each experiment runs the full leakage-safe pipeline independently:
windowing -> split -> train-only chi-square (top 193) -> train-only standardisation
-> training with early stopping on validation macro-F1 -> one test evaluation.

The global seed is set once before the sequence, so results are reproducible when
the 12 runs are executed in the order below.

Outputs (results/main/):
    results_summary.json, comparison_table.csv, per_class_reports.txt,
    selected_features_by_run.json, chi2_rankings/, figures/
"""

import pandas as pd

from evcs_ids.cli import (
    add_training_args,
    base_parser,
    load_dataset,
    output_dir,
    training_config,
)
from evcs_ids.config import MODES, SEED, SETUPS, WINDOW_SIZE
from evcs_ids.models import CNNBiLSTM
from evcs_ids.plotting import (
    plot_confusion,
    plot_learning_curves,
    plot_scores_all_setups,
    plot_scores_by_mode,
    plot_top_features,
    plot_training_dynamics_grid,
)
from evcs_ids.reporting import comparison_table, format_result, per_class_reports, serialisable
from evcs_ids.splits import build_partition
from evcs_ids.training import train_model
from evcs_ids.utils import describe_environment, ensure_dir, get_logger, save_json, set_global_seed


def run_all(clean, feature_cols, cfg, out, log):
    rank_dir = ensure_dir(out / "chi2_rankings")
    all_results, selected_by_run = {}, {}

    set_global_seed(SEED)
    for mode_id, mode_name in MODES:
        for setup in SETUPS:
            run_id = f"{mode_id}__{setup}"
            log.info(f"\n{'#' * 84}\n  {setup.upper()} under {mode_name}\n{'#' * 84}")
            try:
                part = build_partition(clean, feature_cols, mode_id, setup)
                part.ranking.to_csv(rank_dir / f"{run_id}.csv", index=False)
                selected_by_run[run_id] = part.selected_features
                n_tr, n_va, n_te = part.sizes
                log.info(f"  windows={part.meta['window_count']:,}  sessions={part.meta['session_count']}"
                         f"  train/val/test={n_tr}/{n_va}/{n_te}"
                         f"  features={len(part.selected_features)}/{len(feature_cols)}")
                log.info(f"  test support: {part.meta['test_support']}")

                model = CNNBiLSTM(part.X_tr.shape[2], len(part.label_names),
                                  conv_filters=cfg.conv_filters, kernel_size=cfg.kernel_size,
                                  lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)
                res = train_model(model, part.X_tr, part.y_tr, part.X_va, part.y_va,
                                  part.X_te, part.y_te, part.label_names, cfg, loader_seed=SEED)
                log.info(format_result(res, f"{mode_name} | {setup}"))
            except Exception:
                log.exception(f"  Experiment {run_id} failed")
                res = None
            all_results[(mode_id, setup)] = res

    save_json(selected_by_run, out / "selected_features_by_run.json")
    return all_results


def save_reports(all_results, out, log):
    table = comparison_table(all_results)
    table.to_csv(out / "comparison_table.csv", index=False)
    log.info(f"\nCOMPARISON TABLE (percent, except ROC-AUC / MCC / kappa)\n"
             f"{table.round(4).to_string(index=False)}")

    (out / "per_class_reports.txt").write_text(per_class_reports(all_results))
    save_json({f"{m}__{s}": serialisable(r) for (m, s), r in all_results.items() if r is not None},
              out / "results_summary.json")


def save_figures(all_results, out):
    fig_dir = ensure_dir(out / "figures")
    for setup in SETUPS:
        plot_scores_by_mode(all_results, MODES, setup, fig_dir / f"scores_{setup}.png")
        plot_learning_curves(all_results, MODES, setup, fig_dir / f"learning_curves_{setup}.png")
    plot_scores_all_setups(all_results, MODES, SETUPS, fig_dir / "scores_all_setups.png", WINDOW_SIZE)
    plot_training_dynamics_grid(all_results, MODES, SETUPS, fig_dir / "training_dynamics_all.png")

    for mode_id, mode_name in MODES:
        res = all_results.get((mode_id, "16class"))
        if res is None:
            continue
        for normalise, suffix in ((False, "counts"), (True, "norm")):
            plot_confusion(res["y_true"], res["y_pred"], res["label_names"],
                           f"16-class: {mode_name}",
                           fig_dir / f"confusion_16class_{mode_id}_{suffix}.png", normalise)

    ranking_path = out / "chi2_rankings" / "D_session_aware__16class.csv"
    if ranking_path.exists():
        plot_top_features(pd.read_csv(ranking_path), fig_dir / "top20_chi2_features_16class_modeD.png",
                          title="Top 20 chi-square features (16-class, Mode D training split)")


def main():
    parser = add_training_args(base_parser(__doc__))
    args = parser.parse_args()
    out = output_dir(args, "main")
    log = get_logger()
    log.info(describe_environment())

    clean, feature_cols = load_dataset(args.data)
    all_results = run_all(clean, feature_cols, training_config(args), out, log)
    save_reports(all_results, out, log)
    save_figures(all_results, out)
    log.info(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
