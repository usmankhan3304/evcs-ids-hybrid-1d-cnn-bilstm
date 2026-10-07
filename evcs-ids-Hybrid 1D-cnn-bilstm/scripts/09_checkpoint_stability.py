"""Checkpoint-selection stability under small validation sets (16-class).

The stricter modes have only ~50-65 validation windows, so validation macro-F1 is
coarse and the selected epoch could be unstable. For every mode this script reports
the validation support and, over seeds 42-51, the selected epoch, the number of tied
best epochs, the smallest observed macro-F1 step, and the resulting test metrics.
The training procedure is unchanged and test labels are never used for selection.

Outputs (results/checkpoint_stability/):
    validation_support.csv, raw_results.csv, summary.csv, manuscript_table.csv
"""

import numpy as np
import pandas as pd

from evcs_ids.cli import add_training_args, base_parser, load_dataset, output_dir, training_config
from evcs_ids.config import MODES, SEEDS
from evcs_ids.models import CNNBiLSTM
from evcs_ids.splits import build_partition
from evcs_ids.training import train_model
from evcs_ids.utils import get_logger, set_global_seed

SETUP = "16class"


def validation_support(mode_id, mode_name, part):
    counts = np.bincount(part.y_va, minlength=len(part.label_names))
    row = {"mode": mode_id, "mode_name": mode_name, "validation_windows": len(part.y_va),
           "accuracy_one_sample_step_pct": 100.0 / len(part.y_va),
           "min_class_support": int(counts.min()), "max_class_support": int(counts.max()),
           "classes": len(part.label_names)}
    row.update({f"val_support__{name}": int(c) for name, c in zip(part.label_names, counts)})
    return row


def selection_stats(val_f1):
    val_f1 = np.asarray(val_f1, dtype=float)
    best = int(np.nanargmax(val_f1))
    unique = np.unique(np.round(val_f1, 8))
    steps = np.diff(unique)
    steps = steps[steps > 1e-10]
    return {
        "epochs_trained": len(val_f1),
        "best_epoch": best + 1,
        "best_val_macro_f1_pct": 100.0 * val_f1[best],
        "unique_val_macro_f1_values": len(unique),
        "min_observed_positive_macro_f1_change_pct": 100.0 * float(steps.min()) if len(steps) else 0.0,
        "number_of_tied_best_epochs": int(np.isclose(val_f1, val_f1[best], rtol=0.0, atol=1e-8).sum()),
    }


def main():
    args = add_training_args(base_parser(__doc__)).parse_args()
    out = output_dir(args, "checkpoint_stability")
    log = get_logger()
    cfg = training_config(args)
    clean, feature_cols = load_dataset(args.data)

    partitions = {m: build_partition(clean, feature_cols, m, SETUP, verbose=False) for m, _ in MODES}
    support = pd.DataFrame([validation_support(m, name, partitions[m]) for m, name in MODES])
    support.to_csv(out / "validation_support.csv", index=False)
    log.info(f"Validation support:\n{support.iloc[:, :7].to_string(index=False)}")

    rows, total = [], len(MODES) * len(SEEDS)
    for k, ((mode_id, mode_name), seed) in enumerate(((m, s) for m in MODES for s in SEEDS), start=1):
        part = partitions[mode_id]
        set_global_seed(seed)
        model = CNNBiLSTM(part.X_tr.shape[2], len(part.label_names), conv_filters=cfg.conv_filters,
                          lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)
        res = train_model(model, part.X_tr, part.y_tr, part.X_va, part.y_va, part.X_te, part.y_te,
                          part.label_names, cfg, loader_seed=seed, verbose=False)
        row = {"mode": mode_id, "mode_name": mode_name, "seed": seed, "validation_n": len(part.y_va),
               **selection_stats(res["history"]["val_f1"]),
               "test_accuracy_pct": 100.0 * res["accuracy"],
               "test_macro_f1_pct": 100.0 * res["macro_f1"],
               "test_mcc": res["mcc"]}
        rows.append(row)
        log.info(f"[{k}/{total}] {mode_name} seed {seed}: best epoch {row['best_epoch']:>2}  "
                 f"val F1 {row['best_val_macro_f1_pct']:6.2f}%  test acc {row['test_accuracy_pct']:6.2f}%  "
                 f"test F1 {row['test_macro_f1_pct']:6.2f}%  MCC {row['test_mcc']:.4f}")

    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw_results.csv", index=False)

    summary = raw.groupby(["mode", "mode_name"], sort=False).agg(
        n_seeds=("seed", "count"),
        validation_n=("validation_n", "first"),
        best_epoch_mean=("best_epoch", "mean"),
        best_epoch_sd=("best_epoch", "std"),
        best_epoch_min=("best_epoch", "min"),
        best_epoch_max=("best_epoch", "max"),
        val_macro_f1_mean=("best_val_macro_f1_pct", "mean"),
        val_macro_f1_sd=("best_val_macro_f1_pct", "std"),
        test_accuracy_mean=("test_accuracy_pct", "mean"),
        test_accuracy_sd=("test_accuracy_pct", "std"),
        test_macro_f1_mean=("test_macro_f1_pct", "mean"),
        test_macro_f1_sd=("test_macro_f1_pct", "std"),
        test_mcc_mean=("test_mcc", "mean"),
        test_mcc_sd=("test_mcc", "std"),
        mean_unique_val_f1_values=("unique_val_macro_f1_values", "mean"),
        mean_min_positive_f1_step_pct=("min_observed_positive_macro_f1_change_pct", "mean"),
        mean_tied_best_epochs=("number_of_tied_best_epochs", "mean"),
    ).reset_index()
    summary.to_csv(out / "summary.csv", index=False)

    manuscript = summary[["mode_name", "validation_n", "best_epoch_mean", "best_epoch_sd",
                          "best_epoch_min", "best_epoch_max", "test_accuracy_mean", "test_accuracy_sd",
                          "test_macro_f1_mean", "test_macro_f1_sd", "test_mcc_mean", "test_mcc_sd"]]
    manuscript.columns = ["Evaluation Mode", "Validation Windows", "Best Epoch (Mean)", "Best Epoch (SD)",
                          "Best Epoch (Min)", "Best Epoch (Max)", "Test Accuracy Mean (%)",
                          "Test Accuracy SD (%)", "Test Macro-F1 Mean (%)", "Test Macro-F1 SD (%)",
                          "Test MCC Mean", "Test MCC SD"]
    manuscript.to_csv(out / "manuscript_table.csv", index=False)
    log.info(f"\nSummary:\n{manuscript.round(4).to_string(index=False)}\n\nSaved to {out}")


if __name__ == "__main__":
    main()
