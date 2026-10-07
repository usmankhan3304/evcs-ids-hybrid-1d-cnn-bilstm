"""Inspect the raw CSV and audit how capture sessions are detected.

Outputs (results/data_audit/):
    class_distribution.csv            raw / 16-class / 5-class / binary counts
    session_threshold_sensitivity.csv sessions found for different reset thresholds
    sessions_per_class.csv            sessions per class (16-class labels)
    windows_per_class.csv             overlapping vs non-overlapping window counts
"""

import pandas as pd

from evcs_ids.cli import base_parser, output_dir
from evcs_ids.config import WINDOW_SIZE
from evcs_ids.data import (
    backward_time_jumps,
    load_raw,
    preprocess,
    session_threshold_sensitivity,
    sessions_per_class,
)
from evcs_ids.utils import get_logger
from evcs_ids.windowing import make_windows, windows_per_class


def main():
    args = base_parser(__doc__).parse_args()
    out = output_dir(args, "data_audit")
    log = get_logger()

    raw = load_raw(args.data)
    log.info(f"Raw shape: {raw.shape}")
    clean, feature_cols = preprocess(raw)
    log.info(f"After preprocessing: {clean.shape} ({len(feature_cols)} features)")

    dist = pd.concat({
        "raw_attack": raw["Attack"].value_counts(dropna=False),
        "16class": clean["attack_type_16"].value_counts(),
        "5class": clean["label_5"].value_counts(),
        "binary": clean["label_binary"].value_counts(),
    }, axis=1)
    dist.to_csv(out / "class_distribution.csv")
    log.info(f"\nClass distribution:\n{dist.fillna('').to_string()}")

    jumps = backward_time_jumps(raw)
    log.info(f"\nBackward timestamp jumps: {len(jumps)}\n{jumps.describe().to_string()}")

    sens = session_threshold_sensitivity(raw)
    sens.to_csv(out / "session_threshold_sensitivity.csv", index=False)
    log.info(f"\nSession-threshold sensitivity:\n{sens.to_string(index=False)}")

    per_class = sessions_per_class(clean, "attack_type_16")
    per_class.rename("sessions").to_csv(out / "sessions_per_class.csv")
    log.info(f"\nSessions detected: {clean['session_id'].nunique()}")
    log.info(f"Sessions per class:\n{per_class.to_string()}")
    single = per_class[per_class == 1].index.tolist()
    if single:
        log.info(f"Single-session classes (Mode D falls back to a within-session split): {single}")

    overlap = make_windows(clean, feature_cols, "attack_type_16", WINDOW_SIZE, stride=1)
    disjoint = make_windows(clean, feature_cols, "attack_type_16", WINDOW_SIZE, stride=WINDOW_SIZE)
    windows = pd.DataFrame({
        "overlapping": windows_per_class(overlap.counts),
        "non_overlapping": windows_per_class(disjoint.counts),
    })
    windows.to_csv(out / "windows_per_class.csv")
    log.info(f"\nWindows per class (w={WINDOW_SIZE}):\n{windows.to_string()}")
    log.info(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
