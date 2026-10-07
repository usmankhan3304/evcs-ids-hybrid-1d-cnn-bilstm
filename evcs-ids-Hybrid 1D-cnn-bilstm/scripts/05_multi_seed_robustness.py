"""Ten-seed robustness and finite-test-set uncertainty.

Each (mode, setup) partition is built once and reused for seeds 42-51, so only the
training randomness (weight initialisation, dropout, batch order) changes between runs.
Reports mean +/- SD, Student-t 95% CIs over seeds and Wilson 95% intervals for accuracy.
Also writes Wilson intervals for the single-run main results if they exist.

Outputs (results/multi_seed/):
    raw_results.csv, summary.csv, summary.json, publication_table.csv,
    wilson_main_single_run.csv
"""

import numpy as np
import pandas as pd
import torch

from evcs_ids.cli import (
    add_training_args,
    base_parser,
    load_dataset,
    main_results_path,
    output_dir,
    training_config,
)
from evcs_ids.config import MODE_NAMES, MODES, SEED, SEEDS, SETUPS
from evcs_ids.metrics import seed_summary, wilson_ci
from evcs_ids.models import CNNBiLSTM
from evcs_ids.splits import build_partition
from evcs_ids.training import train_model
from evcs_ids.utils import get_logger, load_json, save_json, set_global_seed

CRITICAL_RUNS = [
    ("B_disj_random", "16class"),
    ("C_disj_block", "16class"),
    ("D_session_aware", "16class"),
    ("D_session_aware", "binary"),
]


def publication_table(raw: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        first = raw[(raw.mode_id == r.mode_id) & (raw.setup == r.setup)].iloc[0]
        row = {"mode": r["mode"], "setup": r["setup"], "n_seeds": int(r["n_seeds"]),
               "train_n": int(first.train_n), "val_n": int(first.val_n), "test_n": int(first.test_n)}
        for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
            row[f"{m}_mean_sd"] = f"{r[m + '_mean']:.2f} ± {r[m + '_sd']:.2f}"
        row["mcc_mean_sd"] = f"{r['mcc_mean']:.4f} ± {r['mcc_sd']:.4f}"
        row["kappa_mean_sd"] = f"{r['cohen_kappa_mean']:.4f} ± {r['cohen_kappa_sd']:.4f}"
        row["accuracy_t_ci95"] = f"{r['accuracy_ci95_low']:.2f}–{r['accuracy_ci95_high']:.2f}"
        row["wilson_seed_range"] = f"{r['accuracy_wilson_low_min']:.2f}–{r['accuracy_wilson_high_max']:.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def wilson_for_main_results(path) -> pd.DataFrame:
    results = load_json(path)
    rows = []
    for mode_id, setup in CRITICAL_RUNS:
        res = results.get(f"{mode_id}__{setup}")
        if res is None:
            continue
        yt, yp = np.asarray(res["y_true"]), np.asarray(res["y_pred"])
        correct, n = int(np.sum(yt == yp)), len(yt)
        lo, hi = wilson_ci(correct, n)
        rows.append({"mode": MODE_NAMES[mode_id], "setup": setup, "correct": correct, "test_n": n,
                     "accuracy_pct": 100 * correct / n, "wilson95_low_pct": lo, "wilson95_high_pct": hi})
    return pd.DataFrame(rows)


def main():
    parser = add_training_args(base_parser(__doc__))
    parser.add_argument("--subset", choices=["all", "critical"], default="all",
                        help="'all' = 12 experiments x 10 seeds; 'critical' = B/C/D 16-class + D binary")
    args = parser.parse_args()
    out = output_dir(args, "multi_seed")
    log = get_logger()
    cfg = training_config(args)
    clean, feature_cols = load_dataset(args.data)

    runs = [(m, s) for m, _ in MODES for s in SETUPS] if args.subset == "all" else CRITICAL_RUNS
    partitions = {}
    for mode_id, setup in runs:
        log.info(f"Preparing fixed partition: {mode_id} | {setup}")
        partitions[(mode_id, setup)] = build_partition(clean, feature_cols, mode_id, setup, verbose=False)

    rows, total = [], len(runs) * len(SEEDS)
    for k, ((mode_id, setup), seed) in enumerate(((r, s) for r in runs for s in SEEDS), start=1):
        part = partitions[(mode_id, setup)]
        log.info(f"\n[{k}/{total}] seed {seed}: {mode_id} | {setup}")
        set_global_seed(seed)
        model = CNNBiLSTM(part.X_tr.shape[2], len(part.label_names), conv_filters=cfg.conv_filters,
                          lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)
        res = train_model(model, part.X_tr, part.y_tr, part.X_va, part.y_va, part.X_te, part.y_te,
                          part.label_names, cfg, loader_seed=seed, verbose=False)
        correct = int(np.sum(np.asarray(res["y_true"]) == np.asarray(res["y_pred"])))
        n = len(res["y_true"])
        w_lo, w_hi = wilson_ci(correct, n)
        rows.append({
            "mode_id": mode_id, "mode": MODE_NAMES[mode_id], "setup": setup, "seed": seed,
            "train_n": len(part.y_tr), "val_n": len(part.y_va), "test_n": n, "correct": correct,
            **{m: res[m] * 100 for m in ("accuracy", "macro_precision", "macro_recall",
                                          "macro_f1", "weighted_f1")},
            "mcc": res["mcc"], "cohen_kappa": res["cohen_kappa"],
            "wilson95_low": w_lo, "wilson95_high": w_hi, "train_time_sec": res["train_time_sec"],
        })
        log.info(f"  acc={res['accuracy'] * 100:.2f}%  macro-F1={res['macro_f1'] * 100:.2f}%  "
                 f"MCC={res['mcc']:.4f}")
        del model, res
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw_results.csv", index=False)
    summary = seed_summary(raw, ["mode_id", "mode", "setup"])
    summary.to_csv(out / "summary.csv", index=False)
    save_json(summary.to_dict(orient="records"), out / "summary.json")
    pub = publication_table(raw, summary)
    pub.to_csv(out / "publication_table.csv", index=False)
    log.info(f"\nTen-seed summary:\n{pub.to_string(index=False)}")

    if main_results_path(args).exists():
        wilson = wilson_for_main_results(main_results_path(args))
        wilson.to_csv(out / "wilson_main_single_run.csv", index=False)
        log.info(f"\nWilson 95% intervals, main single-run results:\n{wilson.to_string(index=False)}")

    set_global_seed(SEED)
    log.info(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
