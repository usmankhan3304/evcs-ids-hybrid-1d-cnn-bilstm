"""Matched-size control: overlapping windows with Mode-B sample budgets (16-class).

Mode A has far more (overlapping) windows than Mode B, so the A-vs-B gap mixes window
overlap with training-set size. This control draws overlapping Mode-A windows so that
train, validation and test contain exactly the same per-class counts as the Mode-B
partition (no window is reused across partitions), then trains the same model on both.

Outputs (results/matched_size/):
    partition_audit.csv, matched_size_results.csv, chi2_*.csv, selected_features_*.json
"""

import numpy as np
import pandas as pd

from evcs_ids.cli import add_training_args, base_parser, load_dataset, output_dir, training_config
from evcs_ids.config import SEED, TARGET_COLS, WINDOW_SIZE
from evcs_ids.data import encode_labels
from evcs_ids.models import CNNBiLSTM
from evcs_ids.splits import prepare_from_indices, random_stratified_split
from evcs_ids.training import train_model
from evcs_ids.utils import get_logger, save_json, set_global_seed
from evcs_ids.windowing import make_windows

SETUP = "16class"


def sample_matching(ref_idx, ref_labels, pool_labels, class_names, rng, used):
    """Draw unused pool windows with exactly the per-class counts of `ref_labels[ref_idx]`."""
    chosen = []
    for cls in class_names:
        need = int(np.sum(ref_labels[ref_idx] == cls))
        pool = np.array([i for i in np.where(pool_labels == cls)[0] if int(i) not in used], dtype=int)
        if len(pool) < need:
            raise RuntimeError(f"Not enough overlapping windows for '{cls}': need {need}, have {len(pool)}")
        if need > 0:
            pick = rng.choice(pool, size=need, replace=False)
            chosen.extend(pick.tolist())
            used.update(int(i) for i in pick)
    return np.asarray(chosen, dtype=int)


def main():
    args = add_training_args(base_parser(__doc__)).parse_args()
    out = output_dir(args, "matched_size")
    log = get_logger()
    cfg = training_config(args)
    clean, feature_cols = load_dataset(args.data)

    disj = make_windows(clean, feature_cols, TARGET_COLS[SETUP], WINDOW_SIZE, stride=WINDOW_SIZE)
    y_B, labels_B, _ = encode_labels(disj.labels, SETUP)
    idx_B = random_stratified_split(y_B, seed=SEED)

    ovlp = make_windows(clean, feature_cols, TARGET_COLS[SETUP], WINDOW_SIZE, stride=1)
    y_A, labels_A, _ = encode_labels(ovlp.labels, SETUP)
    assert labels_A == labels_B, "label order differs between overlapping and disjoint windows"

    rng, used = np.random.default_rng(SEED), set()
    idx_AM = [sample_matching(ref, disj.labels, ovlp.labels, labels_B, rng, used) for ref in idx_B]

    audit = []
    for name, ref, match in zip(("train", "validation", "test"), idx_B, idx_AM):
        ref_counts = {c: int(np.sum(disj.labels[ref] == c)) for c in labels_B}
        match_counts = {c: int(np.sum(ovlp.labels[match] == c)) for c in labels_B}
        if ref_counts != match_counts:
            raise AssertionError(f"{name} class counts differ:\nB: {ref_counts}\nA-matched: {match_counts}")
        audit.append({"split": name, "n": len(match), "class_counts_match": True})
    pd.DataFrame(audit).to_csv(out / "partition_audit.csv", index=False)
    log.info(f"Matched partition audit passed:\n{pd.DataFrame(audit).to_string(index=False)}")

    runs = {
        "A-Matched": (ovlp.X, y_A, idx_AM, labels_A, "A_matched_16class"),
        "B": (disj.X, y_B, idx_B, labels_B, "B_reference_16class"),
    }
    rows = []
    for name, (X_all, y_all, (i_tr, i_va, i_te), labels, run_id) in runs.items():
        part = prepare_from_indices(X_all, y_all, i_tr, i_va, i_te, feature_cols, labels)
        part.ranking.to_csv(out / f"chi2_{run_id}.csv", index=False)
        save_json(part.selected_features, out / f"selected_features_{run_id}.json")

        log.info(f"\n--- {name}: train/val/test = {part.sizes} ---")
        set_global_seed(SEED)
        model = CNNBiLSTM(part.X_tr.shape[2], len(labels), conv_filters=cfg.conv_filters,
                          lstm_hidden=cfg.lstm_hidden, dropout=cfg.dropout)
        res = train_model(model, part.X_tr, part.y_tr, part.X_va, part.y_va, part.X_te, part.y_te,
                          labels, cfg, loader_seed=SEED)
        n_tr, n_va, n_te = part.sizes
        rows.append({
            "experiment": name, "seed": SEED, "train_n": n_tr, "val_n": n_va, "test_n": n_te,
            **{k: res[k] * 100 for k in ("accuracy", "macro_precision", "macro_recall",
                                          "macro_f1", "weighted_f1")},
            "mcc": res["mcc"], "cohen_kappa": res["cohen_kappa"],
        })

    table = pd.DataFrame(rows)
    a, b = table.iloc[0], table.iloc[1]
    table["accuracy_difference_AminusB"] = [a["accuracy"] - b["accuracy"], np.nan]
    table["macro_f1_difference_AminusB"] = [a["macro_f1"] - b["macro_f1"], np.nan]
    table.to_csv(out / "matched_size_results.csv", index=False)
    log.info(f"\nMatched-size results:\n{table.round(4).to_string(index=False)}\n\nSaved to {out}")


if __name__ == "__main__":
    main()
