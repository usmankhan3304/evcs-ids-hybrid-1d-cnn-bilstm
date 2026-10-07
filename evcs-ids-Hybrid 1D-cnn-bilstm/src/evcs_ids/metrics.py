"""Classification metrics and confidence-interval helpers."""

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

SUMMARY_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1",
                   "weighted_f1", "mcc", "cohen_kappa"]


def basic_metrics(y_true, y_pred) -> Dict[str, float]:
    """Accuracy, macro/weighted scores, MCC and Cohen's kappa."""
    kw = dict(zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", **kw)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", **kw)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", **kw)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", **kw)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def full_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray,
                 label_names: Sequence[str]) -> Dict:
    """All test metrics reported for the CNN-BiLSTM experiments."""
    n_classes = len(label_names)
    labels = list(range(n_classes))
    kw = dict(zero_division=0)

    out = basic_metrics(y_true, y_pred)
    out["weighted_precision"] = float(precision_score(y_true, y_pred, average="weighted", **kw))
    out["weighted_recall"] = float(recall_score(y_true, y_pred, average="weighted", **kw))

    is_binary = n_classes == 2
    out["binary_f1"] = (float(f1_score(y_true, y_pred, average="binary", pos_label=1, **kw))
                        if is_binary else None)

    for name, fn in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
        per_class = fn(y_true, y_pred, average=None, labels=labels, **kw)
        out[f"per_class_{name}"] = dict(zip(label_names, per_class.tolist()))

    out.update(roc_auc=None, roc_auc_ovr_macro=None, roc_auc_ovr_weighted=None, roc_auc_error=None)
    try:
        if is_binary:
            out["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            out["roc_auc_ovr_macro"] = float(roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro", labels=labels))
            out["roc_auc_ovr_weighted"] = float(roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="weighted", labels=labels))
    except ValueError as err:  # a class is missing from the test fold
        out["roc_auc_error"] = str(err)

    out["classification_report_str"] = classification_report(
        y_true, y_pred, labels=labels, target_names=list(label_names), zero_division=0, digits=4)
    return out


def roc_auc_summary(res: Dict) -> Optional[float]:
    """Binary ROC-AUC if available, otherwise one-vs-rest macro ROC-AUC."""
    if res.get("roc_auc") is not None:
        return res["roc_auc"]
    return res.get("roc_auc_ovr_macro")


def wilson_ci(correct: int, n: int, z: float = 1.959963984540054):
    """Wilson 95% interval for a binomial proportion, in percent."""
    if n <= 0:
        return (np.nan, np.nan)
    p = correct / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return (100.0 * (center - half), 100.0 * (center + half))


def t_ci(values, confidence: float = 0.95):
    """Two-sided Student-t interval for the mean of independent repetitions."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    mean, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    half = stats.t.ppf((1 + confidence) / 2, df=n - 1) * sd / math.sqrt(n)
    return (mean - half, mean + half)


def seed_summary(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    """Mean, SD and t-based 95% CI per group, plus the Wilson accuracy range over seeds.

    `df` needs the SUMMARY_METRICS columns plus `test_n` and `correct`.
    """
    rows = []
    for keys, g in df.groupby(group_cols, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["n_seeds"] = int(len(g))
        for m in SUMMARY_METRICS:
            vals = g[m].astype(float).to_numpy()
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_ci95_low"], row[f"{m}_ci95_high"] = (float(v) for v in t_ci(vals))
        wilson = [wilson_ci(int(r["correct"]), int(r["test_n"])) for _, r in g.iterrows()]
        row["accuracy_wilson_low_min"] = float(min(w[0] for w in wilson))
        row["accuracy_wilson_high_max"] = float(max(w[1] for w in wilson))
        rows.append(row)
    return pd.DataFrame(rows)


def one_vs_rest_accuracy(y_true, y_pred, n_classes: int) -> List[float]:
    """Per-class (TP + TN) / N."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    n = cm.sum()
    acc = []
    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        acc.append(float((n - fp - fn) / n))
    return acc
