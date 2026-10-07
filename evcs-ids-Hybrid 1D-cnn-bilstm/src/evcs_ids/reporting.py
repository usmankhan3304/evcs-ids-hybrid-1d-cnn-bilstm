"""Text/CSV summaries of experiment results."""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .metrics import one_vs_rest_accuracy, roc_auc_summary

NON_SERIALISABLE = ("model", "y_prob")


def serialisable(res: Dict) -> Dict:
    """Drop the model object and the (large) probability matrix."""
    return {k: v for k, v in res.items() if k not in NON_SERIALISABLE}


def format_result(res: Dict, title: str) -> str:
    """Overall and per-class metrics of one experiment as a readable text block."""
    y_true, y_pred = np.asarray(res["y_true"]), np.asarray(res["y_pred"])
    names = res["label_names"]
    support = np.bincount(y_true, minlength=len(names))
    ova_acc = one_vs_rest_accuracy(y_true, y_pred, len(names))

    lines = ["", "=" * 84, f"  {title}", "=" * 84]
    overall = [
        ("Accuracy", f"{res['accuracy'] * 100:.4f} %"),
        ("Precision (macro)", f"{res['macro_precision'] * 100:.4f} %"),
        ("Recall (macro)", f"{res['macro_recall'] * 100:.4f} %"),
        ("F1 (macro)", f"{res['macro_f1'] * 100:.4f} %"),
        ("F1 (weighted)", f"{res['weighted_f1'] * 100:.4f} %"),
    ]
    if res.get("binary_f1") is not None:
        overall.append(("F1 (binary, attack = positive)", f"{res['binary_f1'] * 100:.4f} %"))
    if res.get("roc_auc") is not None:
        overall.append(("ROC-AUC", f"{res['roc_auc']:.6f}"))
    elif res.get("roc_auc_ovr_macro") is not None:
        overall.append(("ROC-AUC OvR (macro)", f"{res['roc_auc_ovr_macro']:.6f}"))
        overall.append(("ROC-AUC OvR (weighted)", f"{res['roc_auc_ovr_weighted']:.6f}"))
    else:
        overall.append(("ROC-AUC", "N/A"))
    overall += [
        ("MCC", f"{res['mcc']:.6f}"),
        ("Cohen's kappa", f"{res['cohen_kappa']:.6f}"),
        ("Train time (s)", f"{res['train_time_sec']:.1f}"),
        ("Parameters", f"{res['n_params']:,}"),
        ("Best epoch (val macro-F1)", f"{res['best_epoch']}"),
        ("Test windows", f"{len(y_true):,}"),
    ]
    lines += [f"    {k:<34}{v:>18}" for k, v in overall]

    lines += ["-" * 84,
              f"    {'Class':<22}{'Precision':>11}{'Recall':>10}{'F1':>10}{'OvR acc':>10}{'N test':>9}"]
    for i, cls in enumerate(names):
        lines.append(
            f"    {cls:<22}{res['per_class_precision'][cls] * 100:>10.2f}%"
            f"{res['per_class_recall'][cls] * 100:>9.2f}%{res['per_class_f1'][cls] * 100:>9.2f}%"
            f"{ova_acc[i] * 100:>9.2f}%{int(support[i]):>9,}")
    lines.append(
        f"    {'Macro average':<22}{res['macro_precision'] * 100:>10.2f}%"
        f"{res['macro_recall'] * 100:>9.2f}%{res['macro_f1'] * 100:>9.2f}%"
        f"{np.mean(ova_acc) * 100:>9.2f}%{int(support.sum()):>9,}")
    lines.append("=" * 84)
    return "\n".join(lines)


def comparison_table(all_results: Dict[Tuple[str, str], Dict]) -> pd.DataFrame:
    """One row per (mode, setup) with the headline metrics in percent."""
    rows = []
    for (mode_id, setup), res in all_results.items():
        if res is None:
            rows.append({"mode": mode_id, "setup": setup})
            continue
        rows.append({
            "mode": mode_id,
            "setup": setup,
            "accuracy": res["accuracy"] * 100,
            "macro_precision": res["macro_precision"] * 100,
            "macro_recall": res["macro_recall"] * 100,
            "macro_f1": res["macro_f1"] * 100,
            "weighted_f1": res["weighted_f1"] * 100,
            "roc_auc": roc_auc_summary(res),
            "mcc": res["mcc"],
            "cohen_kappa": res["cohen_kappa"],
            "test_n": len(res["y_true"]),
        })
    return pd.DataFrame(rows)


def per_class_reports(all_results: Dict[Tuple[str, str], Dict]) -> str:
    out = []
    for (mode_id, setup), res in all_results.items():
        if res is None:
            continue
        out.append(f"\n{'=' * 70}\nMode={mode_id}  Setup={setup}\n{'=' * 70}")
        out.append(res["classification_report_str"])
        out.append(f"  MCC={res['mcc']:.4f}   Cohen-Kappa={res['cohen_kappa']:.4f}")
        if res.get("roc_auc") is not None:
            out.append(f"  ROC-AUC (binary)={res['roc_auc']:.4f}")
        elif res.get("roc_auc_ovr_macro") is not None:
            out.append(f"  ROC-AUC OvR macro={res['roc_auc_ovr_macro']:.4f}  "
                       f"weighted={res['roc_auc_ovr_weighted']:.4f}")
    return "\n".join(out)
