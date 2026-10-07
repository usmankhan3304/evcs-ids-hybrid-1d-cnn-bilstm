"""Chi-square feature selection and standardisation (always fitted on training data)."""

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import chi2
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import TOP_K


def chi2_ranking(X2d: np.ndarray, y: np.ndarray, feature_names: Sequence[str],
                 sanitize: bool = True) -> pd.DataFrame:
    """Rank features by chi-square score on a 2-D matrix.

    The matrix is min-max scaled (chi-square needs non-negative input) using a scaler
    fitted on `X2d` only. With `sanitize`, NaN/inf scores and p-values are replaced
    by 0 and 1 respectively.
    """
    scaled = np.clip(MinMaxScaler().fit_transform(X2d.astype(np.float64)), 0.0, None)
    scores, p_values = chi2(scaled, y)
    if sanitize:
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        p_values = np.nan_to_num(p_values, nan=1.0, posinf=1.0, neginf=1.0)
    ranking = pd.DataFrame({"feature": list(feature_names), "chi2_score": scores, "p_value": p_values})
    return ranking.sort_values("chi2_score", ascending=False).reset_index(drop=True)


def select_top_k(ranking: pd.DataFrame, feature_names: Sequence[str],
                 top_k: int = TOP_K) -> Tuple[np.ndarray, List[str]]:
    feature_names = list(feature_names)
    selected = ranking.head(min(top_k, len(feature_names)))["feature"].tolist()
    indices = np.array([feature_names.index(f) for f in selected], dtype=int)
    return indices, selected


def chi2_select_windows(X_windows: np.ndarray, y: np.ndarray, feature_names: Sequence[str],
                        top_k: int = TOP_K, sanitize: bool = True):
    """Chi-square selection on windowed data of shape (N, W, F).

    Windows are flattened to (N*W, F) and each window label is repeated W times, so
    every time step of the given windows contributes to the score. Pass training
    windows only to keep validation/test data out of the selection.

    Returns (selected column indices, selected feature names, full ranking).
    """
    _, w, n_features = X_windows.shape
    X2d = X_windows.reshape(-1, n_features)
    y2d = np.repeat(y, w)
    ranking = chi2_ranking(X2d, y2d, feature_names, sanitize=sanitize)
    indices, selected = select_top_k(ranking, feature_names, top_k)
    return indices, selected, ranking


def apply_selected_features(X: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return X[:, :, indices]


def standardize(X_tr: np.ndarray, X_va: np.ndarray, X_te: np.ndarray):
    """Fit a StandardScaler on training windows and apply it to all three partitions."""
    n_feat = X_tr.shape[2]
    scaler = StandardScaler().fit(X_tr.reshape(-1, n_feat))

    def transform(X):
        return scaler.transform(X.reshape(-1, n_feat)).reshape(X.shape).astype(np.float32)

    return transform(X_tr), transform(X_va), transform(X_te), scaler
