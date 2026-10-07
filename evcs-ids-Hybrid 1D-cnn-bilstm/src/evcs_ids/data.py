"""Loading, cleaning and labelling of the CICEVSE2024 HPC + kernel-event CSV."""

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import (
    ATTACK_LABEL_FIXES,
    DOS_ATTACKS,
    LABEL_ORDERS,
    METADATA_COLUMNS,
    RECON_ATTACKS,
    SESSION_GAP_SECONDS,
    TARGET_AND_META_COLS,
)


def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def session_ids(time: pd.Series, gap: float = SESSION_GAP_SECONDS) -> pd.Series:
    """Number capture sessions: `time` resets (drops by more than `gap` s) at each new session."""
    return (time.diff().fillna(0) < -gap).cumsum().astype(int)


def to_five_class(attack: str) -> str:
    if attack in ("benign", "backdoor", "cryptojacking"):
        return attack
    if attack in RECON_ATTACKS:
        return "recon"
    if attack in DOS_ATTACKS:
        return "dos"
    return attack


def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Clean the raw frame and build the three target columns.

    Steps: derive `session_id`, normalise attack labels, build binary / 5-class /
    16-class targets, drop metadata columns, coerce features to numeric (NaN -> 0)
    and drop zero-variance features.

    Returns the cleaned frame (features + targets + session_id) and the feature names.
    """
    out = df.copy()
    out["session_id"] = session_ids(out["time"]) if "time" in out.columns else 0

    out["Attack"] = out["Attack"].replace(ATTACK_LABEL_FIXES)
    out["attack_type_16"] = out["Attack"]
    out["label_binary"] = np.where(out["Attack"] == "benign", "benign", "attack")
    out["label_5"] = out["Attack"].map(to_five_class)

    metadata = [c for c in METADATA_COLUMNS if c in out.columns]
    feature_cols = [c for c in out.columns if c not in metadata + TARGET_AND_META_COLS]

    for c in feature_cols:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out[feature_cols] = out[feature_cols].fillna(0)

    nunique = out[feature_cols].nunique()
    keep = [c for c in feature_cols if nunique[c] > 1]
    return out[keep + TARGET_AND_META_COLS].copy(), keep


def encode_labels(y_text: Sequence[str], setup: str):
    """Encode text labels with the fixed class order of `setup`.

    Returns (encoded labels, class names in encoded order, name -> id mapping).
    Classes absent from `y_text` are skipped so ids stay contiguous.
    """
    present = set(y_text)
    order = [name for name in LABEL_ORDERS[setup] if name in present]
    mapping = {name: i for i, name in enumerate(order)}
    y_enc = np.array([mapping[v] for v in y_text], dtype=np.int64)
    return y_enc, order, mapping


# --------------------------------------------------------------------------- #
# Session / timestamp audits on the raw file
# --------------------------------------------------------------------------- #

def backward_time_jumps(raw: pd.DataFrame) -> pd.Series:
    diff = raw["time"].diff()
    return diff[diff < 0]


def session_threshold_sensitivity(raw: pd.DataFrame,
                                  thresholds=(1, 5, 10, 15, 30, 60, 120, 240)) -> pd.DataFrame:
    """Number of sessions detected for a range of reset thresholds."""
    diff = raw["time"].diff()
    rows = []
    for t in thresholds:
        rows.append({
            "threshold_s": t,
            "backward_jumps": int((diff < -t).sum()),
            "sessions": int((diff < -t).cumsum().nunique()),
        })
    return pd.DataFrame(rows)


def sessions_per_class(df: pd.DataFrame, label_col: str, session_col: str = "session_id") -> pd.Series:
    return df.groupby(label_col)[session_col].nunique().sort_values(ascending=False)
