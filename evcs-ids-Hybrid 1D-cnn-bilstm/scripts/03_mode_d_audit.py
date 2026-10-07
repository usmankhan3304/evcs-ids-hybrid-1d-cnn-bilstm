"""Mode-D protocol audit and strict session-held-out metrics (16-class).

Single-session classes cannot be evaluated on an unseen session, so Mode D uses a
within-session block split for them. This script lists the protocol used for every
class and recomputes the Mode-D test metrics with those fallback classes removed.

Requires results/main/results_summary.json (run 02_main_experiments.py first) for the
strict metrics; the audit table itself needs only the dataset.

Outputs (results/mode_d_audit/):
    session_protocol_audit.csv, strict_session_heldout_metrics.csv
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from evcs_ids.cli import base_parser, load_dataset, main_results_path, output_dir
from evcs_ids.config import TARGET_COLS, WINDOW_SIZE
from evcs_ids.data import encode_labels
from evcs_ids.splits import FALLBACK_STRATEGY, session_aware_split_per_class
from evcs_ids.utils import get_logger, load_json
from evcs_ids.windowing import make_windows

SETUP = "16class"


def strict_metrics(y_true, y_pred, fallback_ids):
    keep = ~np.isin(y_true, list(fallback_ids))
    yt, yp = y_true[keep], y_pred[keep]
    labels = np.unique(yt)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, labels=labels, average="macro", zero_division=0)
    f1_w = precision_recall_fscore_support(yt, yp, labels=labels, average="weighted", zero_division=0)[2]
    return {
        "aggregate_test_n": len(y_true),
        "fallback_test_n": int((~keep).sum()),
        "strict_test_n": len(yt),
        "strict_classes": len(labels),
        "accuracy_pct": 100 * accuracy_score(yt, yp),
        "macro_precision_pct": 100 * p,
        "macro_recall_pct": 100 * r,
        "macro_f1_pct": 100 * f1,
        "weighted_f1_pct": 100 * f1_w,
        "mcc": matthews_corrcoef(yt, yp),
        "cohen_kappa": cohen_kappa_score(yt, yp),
    }


def main():
    args = base_parser(__doc__).parse_args()
    out = output_dir(args, "mode_d_audit")
    log = get_logger()
    clean, feature_cols = load_dataset(args.data)

    w = make_windows(clean, feature_cols, TARGET_COLS[SETUP], WINDOW_SIZE, stride=WINDOW_SIZE)
    y_all, label_names, _ = encode_labels(w.labels, SETUP)
    _, _, _, audit = session_aware_split_per_class(y_all, w.sessions, label_names)

    audit_df = pd.DataFrame(audit)
    audit_df["protocol"] = np.where(audit_df["strategy"] == FALLBACK_STRATEGY,
                                    "WITHIN-SESSION FALLBACK", "SESSION HOLD-OUT")
    audit_df.to_csv(out / "session_protocol_audit.csv", index=False)
    log.info(f"Mode-D protocol per class:\n{audit_df.drop(columns='strategy').to_string(index=False)}")

    results_path = main_results_path(args)
    if not results_path.exists():
        log.info(f"\n{results_path} not found; run 02_main_experiments.py for the strict metrics.")
        return

    res = load_json(results_path)[f"D_session_aware__{SETUP}"]
    fallback_ids = set(audit_df.loc[audit_df["strategy"] == FALLBACK_STRATEGY, "class_id"])
    summary = pd.DataFrame([strict_metrics(np.asarray(res["y_true"]), np.asarray(res["y_pred"]),
                                           fallback_ids)])
    summary.to_csv(out / "strict_session_heldout_metrics.csv", index=False)
    log.info(f"\nStrict Mode D (fallback classes excluded):\n{summary.to_string(index=False)}")
    log.info(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
