"""Sliding-window construction that never crosses a class or session boundary."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class Windows:
    X: np.ndarray                 # (n_windows, window_size, n_features)
    labels: np.ndarray            # text label per window
    sessions: np.ndarray          # session id per window
    counts: Dict[Tuple[str, int], int]  # windows per (label, session)


def make_windows(df: pd.DataFrame, feature_cols: List[str], label_col: str,
                 window_size: int, stride: int) -> Windows:
    """Slide windows inside each (label, session_id) group, in row order."""
    Xs, ys, sess, counts = [], [], [], {}

    for (label, session_id), group in df.groupby([label_col, "session_id"], sort=False):
        feats = group[list(feature_cols)].values.astype(np.float32)
        key = (label, int(session_id))
        n = len(feats)
        if n < window_size:
            counts[key] = 0
            continue
        starts = range(0, n - window_size + 1, stride)
        for start in starts:
            Xs.append(feats[start:start + window_size])
            ys.append(label)
            sess.append(int(session_id))
        counts[key] = len(starts)

    if not Xs:
        raise ValueError(f"No windows created for '{label_col}' "
                         f"(window_size={window_size}, stride={stride}).")
    return Windows(np.stack(Xs), np.array(ys), np.array(sess), counts)


def windows_per_class(counts: Dict[Tuple[str, int], int]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for (label, _), n in counts.items():
        summary[label] = summary.get(label, 0) + n
    return summary
