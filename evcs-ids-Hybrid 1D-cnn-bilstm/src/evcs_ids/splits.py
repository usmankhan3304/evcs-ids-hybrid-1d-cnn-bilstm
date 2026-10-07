"""Train/validation/test split strategies and the leakage-safe partition builder.

Evaluation modes
----------------
A  Overlap + Random    stride 1, stratified random 70/15/15
B  Disjoint + Random   stride W, stratified random 70/15/15
C  Disjoint + Block    stride W, per-class chronological 70/15/15
D  Session-aware       stride W, per-class hold-out of the latest recording session(s)
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import SEED, TARGET_COLS, TOP_K, WINDOW_SIZE
from .data import encode_labels
from .features import apply_selected_features, chi2_select_windows, standardize
from .windowing import make_windows

logger = logging.getLogger("evcs_ids")

FALLBACK_STRATEGY = "FALLBACK (within-session block split)"


def random_stratified_split(y: np.ndarray, seed: int = SEED):
    """Stratified 70/15/15 split (modes A and B)."""
    idx = np.arange(len(y))
    idx_tv, idx_te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=y)
    idx_tr, idx_va = train_test_split(idx_tv, test_size=0.1765, random_state=seed,
                                      stratify=y[idx_tv])
    return idx_tr, idx_va, idx_te


def block_split_per_class(y: np.ndarray):
    """Chronological 70/15/15 split inside each class (mode C).

    Classes with at least 3 windows get at least one window in every partition;
    a 2-window class goes train/test and a 1-window class goes to test.
    """
    idx = np.arange(len(y))
    tr, va, te = [], [], []
    for cls in np.unique(y):
        cls_idx = idx[y == cls]
        n = len(cls_idx)
        if n >= 3:
            n_tr = int(round(n * 0.70))
            n_va = int(round(n * 0.15))
            n_te = n - n_tr - n_va
            if n_te < 1:
                n_te = 1
                n_tr = n - n_va - n_te
            if n_va < 1:
                n_va = 1
                n_tr = n - n_va - n_te
            if n_tr < 1:
                n_tr = 1
                n_va = n - n_tr - n_te
            tr.extend(cls_idx[:n_tr])
            va.extend(cls_idx[n_tr:n_tr + n_va])
            te.extend(cls_idx[n_tr + n_va:n_tr + n_va + n_te])
        elif n == 2:
            tr.extend(cls_idx[:1])
            te.extend(cls_idx[1:])
        elif n == 1:
            te.extend(cls_idx[:1])
    return np.array(tr), np.array(va), np.array(te)


def session_aware_split_per_class(y: np.ndarray, sessions: np.ndarray,
                                  label_names: Optional[Sequence[str]] = None):
    """Per-class session-aware split (mode D).

    Sessions are ordered by id, which is chronological by construction.
      >= 3 sessions: latest -> test, second latest -> validation, the rest -> train
         2 sessions: latest -> test, earlier session -> train with its last 15% as validation
         1 session : chronological 70/15/15 block split inside the session (fallback)

    Returns (train idx, val idx, test idx, audit rows).
    """
    idx = np.arange(len(y))
    tr, va, te, audit = [], [], [], []

    for cls in np.unique(y):
        cls_idx = idx[y == cls]
        cls_sess = sessions[cls_idx]
        unique_sess = sorted(np.unique(cls_sess).tolist())
        name = label_names[int(cls)] if label_names is not None else str(cls)

        if len(unique_sess) >= 3:
            test_s, val_s, train_s = unique_sess[-1], unique_sess[-2], unique_sess[:-2]
            tr_idx = cls_idx[np.isin(cls_sess, train_s)]
            va_idx = cls_idx[cls_sess == val_s]
            te_idx = cls_idx[cls_sess == test_s]
            strategy = "SESSION HOLD-OUT"
            sessions_used = (train_s, [val_s], [test_s])
        elif len(unique_sess) == 2:
            train_s, test_s = unique_sess
            train_pool = cls_idx[cls_sess == train_s]
            n_va = max(1, int(round(len(train_pool) * 0.15)))
            tr_idx = train_pool[:len(train_pool) - n_va]
            va_idx = train_pool[len(train_pool) - n_va:]
            te_idx = cls_idx[cls_sess == test_s]
            strategy = "SESSION HOLD-OUT (2 sessions)"
            sessions_used = ([train_s], [train_s], [test_s])
        else:
            n = len(cls_idx)
            n_tr = int(round(n * 0.70))
            n_va = int(round(n * 0.15))
            tr_idx = cls_idx[:n_tr]
            va_idx = cls_idx[n_tr:n_tr + n_va]
            te_idx = cls_idx[n_tr + n_va:]
            strategy = FALLBACK_STRATEGY
            sessions_used = (unique_sess, unique_sess, unique_sess)

        tr.extend(tr_idx)
        va.extend(va_idx)
        te.extend(te_idx)
        audit.append({
            "class_id": int(cls),
            "class": name,
            "strategy": strategy,
            "n_sessions": len(unique_sess),
            "train_sessions": sessions_used[0],
            "val_sessions": sessions_used[1],
            "test_sessions": sessions_used[2],
            "train_n": len(tr_idx),
            "val_n": len(va_idx),
            "test_n": len(te_idx),
        })

    return np.array(tr), np.array(va), np.array(te), audit


def format_session_audit(audit: List[Dict]) -> str:
    table = pd.DataFrame(audit)[
        ["class", "strategy", "n_sessions", "train_n", "val_n", "test_n", "test_sessions"]
    ]
    return table.to_string(index=False)


def stride_for_mode(mode: str, window_size: int = WINDOW_SIZE) -> int:
    return 1 if mode == "A_ovlp_random" else window_size


def split_indices(mode: str, y: np.ndarray, sessions: np.ndarray, label_names=None,
                  seed: int = SEED, verbose: bool = True):
    if mode in ("A_ovlp_random", "B_disj_random"):
        return random_stratified_split(y, seed)
    if mode == "C_disj_block":
        return block_split_per_class(y)
    if mode == "D_session_aware":
        idx_tr, idx_va, idx_te, audit = session_aware_split_per_class(y, sessions, label_names)
        if verbose:
            fallback = [r["class"] for r in audit if r["strategy"] == FALLBACK_STRATEGY]
            if fallback:
                logger.info("  Mode D fallback (single-session classes): %s", fallback)
            logger.info("\n%s\n", format_session_audit(audit))
        return idx_tr, idx_va, idx_te
    raise ValueError(f"Unknown mode: {mode}")


@dataclass
class Partition:
    X_tr: np.ndarray
    X_va: np.ndarray
    X_te: np.ndarray
    y_tr: np.ndarray
    y_va: np.ndarray
    y_te: np.ndarray
    label_names: List[str]
    selected_features: List[str]
    ranking: pd.DataFrame
    meta: Dict = field(default_factory=dict)

    @property
    def sizes(self):
        return len(self.y_tr), len(self.y_va), len(self.y_te)


def prepare_from_indices(X_all, y_all, idx_tr, idx_va, idx_te, feature_cols,
                         label_names, top_k: int = TOP_K, select: bool = True,
                         sanitize: bool = True, y_tr_override=None) -> Partition:
    """Train-only chi-square selection + train-only standardisation for given indices.

    `y_tr_override` replaces the training labels used for chi-square scoring
    (used by the label-permutation control).
    """
    X_tr, X_va, X_te = X_all[idx_tr], X_all[idx_va], X_all[idx_te]
    y_tr, y_va, y_te = y_all[idx_tr], y_all[idx_va], y_all[idx_te]
    y_fit = y_tr if y_tr_override is None else y_tr_override

    if select:
        sel_idx, selected, ranking = chi2_select_windows(X_tr, y_fit, feature_cols, top_k, sanitize)
        X_tr, X_va, X_te = (apply_selected_features(X, sel_idx) for X in (X_tr, X_va, X_te))
    else:
        selected, ranking = list(feature_cols), pd.DataFrame()

    X_tr, X_va, X_te, _ = standardize(X_tr, X_va, X_te)
    return Partition(X_tr, X_va, X_te, y_tr, y_va, y_te, list(label_names), selected, ranking)


def build_partition(clean: pd.DataFrame, feature_cols: List[str], mode: str, setup: str,
                    window_size: int = WINDOW_SIZE, top_k: int = TOP_K, seed: int = SEED,
                    verbose: bool = True) -> Partition:
    """Leakage-safe pipeline for one (mode, setup) experiment.

    1. window inside (class, session) groups   2. split windows
    3. chi-square on training windows only       4. standardise on training windows only
    """
    w = make_windows(clean, feature_cols, TARGET_COLS[setup], window_size, stride_for_mode(mode, window_size))
    y_all, label_names, mapping = encode_labels(w.labels, setup)
    idx_tr, idx_va, idx_te = split_indices(mode, y_all, w.sessions, label_names, seed, verbose)

    part = prepare_from_indices(w.X, y_all, idx_tr, idx_va, idx_te, feature_cols, label_names, top_k)
    part.meta = {
        "label_mapping": mapping,
        "window_count": int(len(w.X)),
        "session_count": int(len(np.unique(w.sessions))),
        "test_support": dict(zip(label_names,
                                 np.bincount(part.y_te, minlength=len(label_names)).tolist())),
    }
    return part
