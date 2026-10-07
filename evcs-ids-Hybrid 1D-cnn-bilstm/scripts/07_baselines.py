"""Architecture and windowing baselines for the binary task.

1. Row-level Random Forest       one observation -> one prediction
     a) all candidate features (class-balanced)
     b) top-193 chi-square features fitted on the training rows
2. Window-level Random Forest    flattened 20-step windows, evaluation modes A-D
3. Mode A ablation               CNN-only, BiLSTM-only and CNN-BiLSTM with the main trainer
4. Modes B-D plain baselines     simple CNN and BiLSTM (unweighted loss, early stopping on
                                 validation loss)

Outputs (results/baselines/):
    rf_row_level_chi2_193.csv, rf_row_level_chi2_193_features.csv,
    rf_window_modes_A_to_D.csv, mode_a_architecture_ablation.csv,
    plain_cnn_bilstm_modes_BCD.csv, mode_a_architecture_ablation.png
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from evcs_ids.cli import add_training_args, base_parser, load_dataset, output_dir, training_config
from evcs_ids.config import SEED, TOP_K
from evcs_ids.features import chi2_ranking, select_top_k
from evcs_ids.metrics import basic_metrics
from evcs_ids.models import BiLSTMOnly, CNNBiLSTM, CNNOnly, PlainBiLSTM, PlainCNN
from evcs_ids.plotting import plot_metric_bars
from evcs_ids.splits import build_partition
from evcs_ids.training import train_model, train_plain_baseline
from evcs_ids.utils import get_logger, set_global_seed

RF_TREES = 300
WINDOW_MODES = {"A": "A_ovlp_random", "B": "B_disj_random", "C": "C_disj_block", "D": "D_session_aware"}
BINARY_ORDER = ["benign", "attack"]


def row_level_split(clean, feature_cols, seed=SEED):
    """Stratified 70/15/15 split of individual rows (no windowing)."""
    idx, y = np.arange(len(clean)), clean["label_binary"].to_numpy()
    idx_tr, idx_tmp, _, y_tmp = train_test_split(idx, y, test_size=0.30, stratify=y, random_state=seed)
    idx_va, idx_te, _, _ = train_test_split(idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp,
                                            random_state=seed)
    X = clean[feature_cols].to_numpy(dtype=np.float32)
    return {"X_tr": X[idx_tr], "X_va": X[idx_va], "X_te": X[idx_te],
            "y_tr": y[idx_tr], "y_va": y[idx_va], "y_te": y[idx_te]}


def random_forest(class_weight="balanced"):
    return RandomForestClassifier(n_estimators=RF_TREES, random_state=SEED, n_jobs=-1,
                                  class_weight=class_weight)


def fit_rf(name, X_tr, y_tr, X_te, y_te, class_weight="balanced"):
    t0 = time.time()
    rf = random_forest(class_weight).fit(X_tr, y_tr)
    pred = rf.predict(X_te)
    return {"experiment": name, **basic_metrics(y_te, pred), "train_time_sec": time.time() - t0}, pred


def rf_row_level_chi2(rows, feature_cols, out, log):
    X_tr, X_va, X_te = (rows[k].astype(np.float64) for k in ("X_tr", "X_va", "X_te"))
    ranking = chi2_ranking(X_tr, rows["y_tr"], feature_cols)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    idx, _ = select_top_k(ranking, feature_cols, TOP_K)
    ranking.head(TOP_K).to_csv(out / "rf_row_level_chi2_193_features.csv", index=False)

    rf = random_forest(class_weight=None).fit(X_tr[:, idx], rows["y_tr"])
    val_acc = float(np.mean(rf.predict(X_va[:, idx]) == rows["y_va"]))
    pred = rf.predict(X_te[:, idx])
    result = {"representation": "single observation, train-only chi-square", "features": len(idx),
              "candidate_features": len(feature_cols), "validation_accuracy": val_acc,
              **basic_metrics(rows["y_te"], pred),
              "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te)}
    pd.DataFrame([result]).to_csv(out / "rf_row_level_chi2_193.csv", index=False)

    cm = confusion_matrix(rows["y_te"], pred, labels=BINARY_ORDER)
    log.info(f"Row-level RF, {len(idx)} chi-square features: acc={result['accuracy'] * 100:.4f}%  "
             f"macro-F1={result['macro_f1'] * 100:.4f}%  MCC={result['mcc']:.4f}")
    log.info(classification_report(rows["y_te"], pred, labels=BINARY_ORDER, zero_division=0, digits=4))
    log.info(f"Confusion matrix (rows = true, cols = predicted, order {BINARY_ORDER}):\n{cm}")


def mode_a_ablation(part, cfg, row_rf, window_rf, out, log):
    """CNN-only, BiLSTM-only and CNN-BiLSTM on the same Mode-A binary partition.

    Models are built in sequence after a single seed reset, and each training run
    re-seeds before its first epoch.
    """
    set_global_seed(SEED)
    n_feat, n_cls = part.X_tr.shape[2], len(part.label_names)
    builders = [
        ("CNN_only", lambda: CNNOnly(n_feat, n_cls, cfg.conv_filters, dropout=cfg.dropout)),
        ("BiLSTM_only", lambda: BiLSTMOnly(n_feat, n_cls, cfg.lstm_hidden, cfg.dropout)),
        ("CNN_BiLSTM", lambda: CNNBiLSTM(n_feat, n_cls, conv_filters=cfg.conv_filters,
                                         lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)),
    ]
    rows = [row_rf, window_rf]
    for name, build in builders:
        log.info(f"\n--- Mode A binary: {name} ---")
        res = train_model(build(), part.X_tr, part.y_tr, part.X_va, part.y_va, part.X_te, part.y_te,
                          part.label_names, cfg, loader_seed=SEED, reseed=SEED, log_every=10)
        rows.append({"experiment": name,
                     **{k: res[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                            "weighted_f1", "mcc", "cohen_kappa", "train_time_sec",
                                            "n_params")}})

    table = pd.DataFrame(rows)
    table.to_csv(out / "mode_a_architecture_ablation.csv", index=False)
    plot_metric_bars(["Row-level RF", "RF: flattened window", "CNN-only", "BiLSTM-only", "CNN-BiLSTM"],
                     table["accuracy"] * 100, table["macro_f1"] * 100,
                     "Mode A binary: baseline comparison", out / "mode_a_architecture_ablation.png")
    log.info(f"\nMode A ablation:\n{table.round(4).to_string(index=False)}")


def plain_baselines(partitions, cfg, out, log):
    rows = []
    for label in ("B", "C", "D"):
        part = partitions[label]
        n_feat = part.X_tr.shape[-1]
        for arch, build in (
            ("CNN-only", lambda: PlainCNN(n_feat, part.X_tr.shape[1], 2, cfg.conv_filters, cfg.dropout)),
            ("BiLSTM-only", lambda: PlainBiLSTM(n_feat, 2, cfg.lstm_hidden, cfg.dropout)),
        ):
            set_global_seed(SEED)
            res = train_plain_baseline(build(), part.X_tr, part.y_tr, part.X_va, part.y_va,
                                       part.X_te, part.y_te, cfg, name=f"{arch} mode {label}")
            res.pop("model")
            rows.append({"mode": label, "architecture": arch, **res})
            log.info(f"  {arch} mode {label}: acc={res['accuracy'] * 100:.2f}%  "
                     f"macro-F1={res['macro_f1'] * 100:.2f}%  MCC={res['mcc']:.4f}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "plain_cnn_bilstm_modes_BCD.csv", index=False)
    log.info(f"\nPlain baselines, modes B-D:\n{table.round(4).to_string(index=False)}")


def main():
    args = add_training_args(base_parser(__doc__)).parse_args()
    out = output_dir(args, "baselines")
    log = get_logger()
    cfg = training_config(args)
    clean, feature_cols = load_dataset(args.data)

    rows = row_level_split(clean, feature_cols)
    rf_row_level_chi2(rows, feature_cols, out, log)

    row_rf, _ = fit_rf("RF_row_level_all_features", rows["X_tr"], rows["y_tr"], rows["X_te"], rows["y_te"])
    row_rf.update(mode="row level", representation="single observation",
                  train_n=len(rows["y_tr"]), val_n=len(rows["y_va"]), test_n=len(rows["y_te"]))

    partitions, rf_rows = {}, []
    for label, mode_id in WINDOW_MODES.items():
        part = build_partition(clean, feature_cols, mode_id, "binary", verbose=False)
        partitions[label] = part
        res, _ = fit_rf(f"RF_flattened_window_mode_{label}", part.X_tr.reshape(len(part.X_tr), -1),
                        part.y_tr, part.X_te.reshape(len(part.X_te), -1), part.y_te)
        n_tr, n_va, n_te = part.sizes
        res.update(mode=label, representation="flattened 20-step window",
                   train_n=n_tr, val_n=n_va, test_n=n_te)
        rf_rows.append(res)
        log.info(f"RF window mode {label}: acc={res['accuracy'] * 100:.2f}%  "
                 f"macro-F1={res['macro_f1'] * 100:.2f}%  MCC={res['mcc']:.4f}")
    pd.DataFrame(rf_rows + [row_rf]).to_csv(out / "rf_window_modes_A_to_D.csv", index=False)

    mode_a_ablation(partitions["A"], cfg, row_rf, rf_rows[0], out, log)
    plain_baselines(partitions, cfg, out, log)
    log.info(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
