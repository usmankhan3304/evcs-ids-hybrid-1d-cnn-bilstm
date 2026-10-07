"""Does chi-square feature selection leak, and does it help? (Mode A, 16-class)

Three CNN-BiLSTM runs on the same Mode-A split, differing only in feature selection:
    train-only   chi-square fitted on training windows (the method used in the study)
    full-data    chi-square fitted on train + validation + test (deliberately leaky control)
    none         all candidate features, no selection (ablation)
Standardisation is always fitted on the training windows only.

Outputs (results/feature_selection/):
    chi2_ranking_{train_only,full_data}.csv, selected_features_{train_only,full_data}.csv,
    selection_overlap.csv, leakage_control.csv, selection_ablation.csv
"""

import numpy as np
import pandas as pd

from evcs_ids.cli import add_training_args, base_parser, load_dataset, output_dir, training_config
from evcs_ids.config import SEED, TARGET_COLS, TOP_K, WINDOW_SIZE
from evcs_ids.data import encode_labels
from evcs_ids.features import apply_selected_features, chi2_select_windows, standardize
from evcs_ids.models import CNNBiLSTM
from evcs_ids.splits import random_stratified_split
from evcs_ids.training import train_model
from evcs_ids.utils import get_logger, set_global_seed
from evcs_ids.windowing import make_windows

SETUP = "16class"
METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "mcc", "cohen_kappa"]


def train_on(X_tr, X_va, X_te, y_tr, y_va, y_te, label_names, cfg, log, title):
    log.info(f"\n--- {title}: {X_tr.shape[2]} features ---")
    X_tr, X_va, X_te, _ = standardize(X_tr, X_va, X_te)
    set_global_seed(SEED)
    model = CNNBiLSTM(X_tr.shape[2], len(label_names), conv_filters=cfg.conv_filters,
                      lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)
    res = train_model(model, X_tr, y_tr, X_va, y_va, X_te, y_te, label_names, cfg, loader_seed=SEED)
    return {k: res[k] for k in METRICS}


def main():
    args = add_training_args(base_parser(__doc__)).parse_args()
    out = output_dir(args, "feature_selection")
    log = get_logger()
    cfg = training_config(args)
    clean, feature_cols = load_dataset(args.data)

    w = make_windows(clean, feature_cols, TARGET_COLS[SETUP], WINDOW_SIZE, stride=1)
    y_all, label_names, _ = encode_labels(w.labels, SETUP)
    idx_tr, idx_va, idx_te = random_stratified_split(y_all, seed=SEED)
    X_tr, X_va, X_te = w.X[idx_tr], w.X[idx_va], w.X[idx_te]
    y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]
    log.info(f"Mode A 16-class: train/val/test = {len(y_tr)}/{len(y_va)}/{len(y_te)}")

    selections = {
        "train_only": chi2_select_windows(X_tr, y_tr, feature_cols, TOP_K, sanitize=False),
        "full_data": chi2_select_windows(np.concatenate([X_tr, X_va, X_te]),
                                         np.concatenate([y_tr, y_va, y_te]),
                                         feature_cols, TOP_K, sanitize=False),
    }
    for name, (_, selected, ranking) in selections.items():
        ranking.to_csv(out / f"chi2_ranking_{name}.csv", index=False)
        pd.DataFrame({"rank": np.arange(1, len(selected) + 1), "feature": selected}).to_csv(
            out / f"selected_features_{name}.csv", index=False)

    train_set, full_set = (set(selections[k][1]) for k in ("train_only", "full_data"))
    overlap = pd.DataFrame([{
        "candidate_features": len(feature_cols), "top_k": TOP_K,
        "common_selected": len(train_set & full_set),
        "only_train_only": len(train_set - full_set),
        "only_full_data": len(full_set - train_set),
        "selection_overlap_percent": 100.0 * len(train_set & full_set) / TOP_K,
    }])
    overlap.to_csv(out / "selection_overlap.csv", index=False)
    log.info(f"\nSelected-feature overlap:\n{overlap.to_string(index=False)}")

    results = {}
    for name, (idx, _, _) in selections.items():
        results[name] = train_on(*(apply_selected_features(X, idx) for X in (X_tr, X_va, X_te)),
                                 y_tr, y_va, y_te, label_names, cfg, log, f"chi-square {name}")
    results["none"] = train_on(X_tr, X_va, X_te, y_tr, y_va, y_te, label_names, cfg, log,
                               "no feature selection")

    leakage = pd.DataFrame([
        {"pipeline": "train-only chi-square (study)", "selection_scope": "train", **results["train_only"]},
        {"pipeline": "full-data chi-square (leaky control)", "selection_scope": "train+val+test",
         **results["full_data"]},
    ])
    leakage.to_csv(out / "leakage_control.csv", index=False)

    ablation = pd.DataFrame([
        {"pipeline": "train-only chi-square", "features": TOP_K, **results["train_only"]},
        {"pipeline": "no feature selection", "features": len(feature_cols), **results["none"]},
    ])
    ablation.to_csv(out / "selection_ablation.csv", index=False)

    log.info(f"\nLeakage control:\n{leakage.round(4).to_string(index=False)}")
    log.info(f"\nSelection ablation:\n{ablation.round(4).to_string(index=False)}")
    diff = {m: results["train_only"][m] - results["none"][m] for m in ("accuracy", "macro_f1", "mcc")}
    log.info(f"\nTrain-only chi-square minus no selection: accuracy {diff['accuracy'] * 100:+.4f} pp, "
             f"macro-F1 {diff['macro_f1'] * 100:+.4f} pp, MCC {diff['mcc']:+.6f}")
    log.info(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
