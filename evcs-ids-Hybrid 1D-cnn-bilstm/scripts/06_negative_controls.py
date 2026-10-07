"""Controls for the perfect Mode-A binary result.

1. Feature audit      - do three high-ranked kernel counters behave like cumulative
                        (non-decreasing) counters within sessions?
2. Single feature     - logistic regression on the 20-step sequence of one feature;
                        the feature is chosen on validation accuracy, then tested once.
3. Label permutation  - train/validation labels are shuffled (test labels untouched),
                        chi-square is refitted on the shuffled labels and the same
                        CNN-BiLSTM is trained; repeated for seeds 42-51.

All controls use the Mode-A binary windows and the same random split as the main study.

Outputs (results/negative_controls/):
    feature_audit.csv, single_feature_validation_ranking.csv, single_feature_test_result.csv,
    permutation_results.csv, permutation_mean_sd.csv, permutation_chi2/, control_summary.csv
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.preprocessing import StandardScaler

from evcs_ids.cli import (
    add_training_args,
    base_parser,
    load_dataset,
    main_results_path,
    output_dir,
    training_config,
)
from evcs_ids.config import SEED, SEEDS, TARGET_COLS, WINDOW_SIZE
from evcs_ids.data import encode_labels
from evcs_ids.models import CNNBiLSTM
from evcs_ids.splits import prepare_from_indices, random_stratified_split
from evcs_ids.training import train_model
from evcs_ids.utils import ensure_dir, get_logger, load_json, set_global_seed
from evcs_ids.windowing import make_windows

AUDIT_FEATURES = ["jbd2_jbd2_checkpoint", "net_netif_rx", "sched_sched_wakeup_new"]


def feature_audit(clean: pd.DataFrame, features) -> pd.DataFrame:
    rows = []
    for feature in features:
        if feature not in clean.columns:
            rows.append({"feature": feature, "present": False})
            continue
        values = pd.to_numeric(clean[feature], errors="coerce")
        inc = dec = eq = pairs = 0
        for _, session in clean.groupby("session_id", sort=False):
            x = pd.to_numeric(session[feature], errors="coerce").dropna().to_numpy()
            if len(x) < 2:
                continue
            d = np.diff(x)
            dec += int(np.sum(d < 0))
            inc += int(np.sum(d > 0))
            eq += int(np.sum(d == 0))
            pairs += len(d)
        rows.append({
            "feature": feature, "present": True,
            "minimum": float(values.min()), "maximum": float(values.max()),
            "zero_fraction": float((values == 0).mean()),
            "within_session_decreases": dec, "within_session_increases": inc,
            "within_session_equal_pairs": eq, "valid_pairs": pairs,
            "nondecreasing_fraction": (inc + eq) / pairs if pairs else np.nan,
        })
    return pd.DataFrame(rows)


def single_feature_baseline(X_all, y_all, idx_tr, idx_va, idx_te, feature_cols):
    """Pick the feature with the best validation accuracy, then evaluate it once on test."""
    def fit(j, idx_eval):
        scaler = StandardScaler()
        clf = LogisticRegression(max_iter=2000, random_state=SEED)
        clf.fit(scaler.fit_transform(X_all[idx_tr, :, j]), y_all[idx_tr])
        return clf.predict(scaler.transform(X_all[idx_eval, :, j]))

    ranking = pd.DataFrame([
        {"feature": name, "validation_accuracy": accuracy_score(y_all[idx_va], fit(j, idx_va))}
        for j, name in enumerate(feature_cols)
    ]).sort_values("validation_accuracy", ascending=False).reset_index(drop=True)

    best = ranking.iloc[0]["feature"]
    y_te, pred = y_all[idx_te], fit(feature_cols.index(best), idx_te)
    test = {
        "feature": best,
        "validation_accuracy": float(ranking.iloc[0]["validation_accuracy"]),
        "test_accuracy": float(accuracy_score(y_te, pred)),
        "test_macro_f1": float(f1_score(y_te, pred, average="macro")),
        "test_mcc": float(matthews_corrcoef(y_te, pred)),
        "train_n": len(idx_tr), "validation_n": len(idx_va), "test_n": len(idx_te),
    }
    return ranking, test


def permutation_run(seed, X_all, y_all, idx_tr, idx_va, idx_te, feature_cols, label_names, cfg, rank_dir):
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    y_tr_perm = rng.permutation(y_all[idx_tr])
    y_va_perm = rng.permutation(y_all[idx_va])

    part = prepare_from_indices(X_all, y_all, idx_tr, idx_va, idx_te, feature_cols, label_names,
                                y_tr_override=y_tr_perm)
    part.ranking.to_csv(rank_dir / f"seed_{seed}.csv", index=False)

    model = CNNBiLSTM(part.X_tr.shape[2], len(label_names), conv_filters=cfg.conv_filters,
                      lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)
    res = train_model(model, part.X_tr, y_tr_perm, part.X_va, y_va_perm, part.X_te, part.y_te,
                      label_names, cfg, loader_seed=SEED)
    return {
        "permutation_seed": seed, "train_n": len(idx_tr), "validation_n": len(idx_va),
        "test_n": len(idx_te),
        **{k: res[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                               "weighted_f1", "mcc", "cohen_kappa", "train_time_sec")},
    }


def main():
    parser = add_training_args(base_parser(__doc__))
    parser.add_argument("--skip-permutation", action="store_true",
                        help="skip the (expensive) label-permutation runs")
    args = parser.parse_args()
    out = output_dir(args, "negative_controls")
    log = get_logger()
    cfg = training_config(args)
    clean, feature_cols = load_dataset(args.data)

    audit = feature_audit(clean, AUDIT_FEATURES)
    audit.to_csv(out / "feature_audit.csv", index=False)
    log.info(f"Feature audit:\n{audit.to_string(index=False)}")

    w = make_windows(clean, feature_cols, TARGET_COLS["binary"], WINDOW_SIZE, stride=1)
    y_all, label_names, _ = encode_labels(w.labels, "binary")
    idx_tr, idx_va, idx_te = random_stratified_split(y_all, seed=SEED)
    log.info(f"\nMode-A binary windows: train/val/test = {len(idx_tr)}/{len(idx_va)}/{len(idx_te)}")

    ranking, single = single_feature_baseline(w.X, y_all, idx_tr, idx_va, idx_te, feature_cols)
    ranking.to_csv(out / "single_feature_validation_ranking.csv", index=False)
    pd.DataFrame([single]).to_csv(out / "single_feature_test_result.csv", index=False)
    log.info(f"\nBest single feature (validation-selected):\n{pd.Series(single).to_string()}")

    summary = []
    if main_results_path(args).exists():
        main_res = load_json(main_results_path(args)).get("A_ovlp_random__binary")
        if main_res:
            summary.append({"experiment": "CNN-BiLSTM, Mode A binary (main study)",
                            **{k: main_res[k] for k in ("accuracy", "macro_f1", "mcc")}})
    summary.append({"experiment": f"Best single feature ({single['feature']}), logistic regression",
                    "accuracy": single["test_accuracy"], "macro_f1": single["test_macro_f1"],
                    "mcc": single["test_mcc"]})

    if not args.skip_permutation:
        rank_dir = ensure_dir(out / "permutation_chi2")
        perm = []
        for seed in SEEDS:
            log.info(f"\n--- Label permutation, seed {seed} ---")
            perm.append(permutation_run(seed, w.X, y_all, idx_tr, idx_va, idx_te, feature_cols,
                                        label_names, cfg, rank_dir))
            log.info(f"  acc={perm[-1]['accuracy'] * 100:.2f}%  macro-F1={perm[-1]['macro_f1'] * 100:.2f}%"
                     f"  MCC={perm[-1]['mcc']:.4f}")
        perm = pd.DataFrame(perm)
        perm.to_csv(out / "permutation_results.csv", index=False)
        stats = {"n_permutations": len(perm)}
        for m in ("accuracy", "macro_f1", "mcc"):
            stats[f"{m}_mean"] = perm[m].mean()
            stats[f"{m}_sd"] = perm[m].std(ddof=1)
        mean_sd = pd.DataFrame([stats])
        mean_sd.to_csv(out / "permutation_mean_sd.csv", index=False)
        log.info(f"\nPermutation mean / SD:\n{mean_sd.to_string(index=False)}")
        summary += [{"experiment": f"CNN-BiLSTM, permuted labels (seed {int(r.permutation_seed)})",
                     "accuracy": r.accuracy, "macro_f1": r.macro_f1, "mcc": r.mcc}
                    for r in perm.itertuples()]

    summary = pd.DataFrame(summary)
    summary.to_csv(out / "control_summary.csv", index=False)
    log.info(f"\nControl summary:\n{summary.to_string(index=False)}\n\nSaved to {out}")


if __name__ == "__main__":
    main()
