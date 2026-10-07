"""Figures. All functions save to disk and close the figure."""

from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

DPI = 200


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _short(mode_name: str) -> str:
    return mode_name.split(":")[0]


def plot_confusion(y_true, y_pred, labels: Sequence[str], title: str, path, normalise=False):
    n = len(labels)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n))).astype(float)
    if normalise:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(max(5.0, 0.45 * n + 2.0), max(4.4, 0.40 * n + 1.8)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=(1.0 if normalise else None))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title + (" (normalised)" if normalise else ""))
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(n):
        for j in range(n):
            if not normalise and cm[i, j] == 0:
                continue
            ax.text(j, i, format(cm[i, j], ".2f" if normalise else ".0f"), ha="center",
                    va="center", fontsize=7, color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    _save(fig, path)


def plot_scores_by_mode(all_results: Dict, modes: List[Tuple[str, str]], setup: str, path):
    """Accuracy and macro-F1 bars with MCC on a secondary axis, for one setup."""
    res = [all_results.get((m, setup)) for m, _ in modes]
    accs = [r["accuracy"] * 100 if r else 0 for r in res]
    f1s = [r["macro_f1"] * 100 if r else 0 for r in res]
    mccs = [r["mcc"] if r else 0 for r in res]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    x, width = np.arange(len(modes)), 0.28
    b1 = ax.bar(x - width, accs, width, label="Accuracy", edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x, f1s, width, label="Macro-F1", edgecolor="black", linewidth=0.5)
    ax2 = ax.twinx()
    ax2.plot(x, mccs, "D--", color="#2ca02c", linewidth=1.5, markersize=6, label="MCC")
    ax2.set_ylabel("MCC")
    ax2.set_ylim(-0.05, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in modes])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 110)
    ax.set_title(f"{setup}: accuracy, macro-F1 and MCC across modes")
    ax.grid(alpha=0.25, axis="y")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)
    for bars, vals in ((b1, accs), (b2, f1s)):
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
    _save(fig, path)


def plot_scores_all_setups(all_results: Dict, modes, setups, path, window_size: int):
    fig, axes = plt.subplots(1, len(setups), figsize=(16, 4.4), sharey=True)
    x, width = np.arange(len(modes)), 0.36
    for ax, setup in zip(np.atleast_1d(axes), setups):
        res = [all_results.get((m, setup)) for m, _ in modes]
        ax.bar(x - width / 2, [r["accuracy"] * 100 if r else 0 for r in res], width,
               label="Accuracy", edgecolor="black", linewidth=0.5)
        ax.bar(x + width / 2, [r["macro_f1"] * 100 if r else 0 for r in res], width,
               label="Macro-F1", edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([_short(n) for _, n in modes])
        ax.set_title(setup)
        ax.set_ylim(0, 110)
        ax.grid(alpha=0.25, axis="y")
    axes[0].set_ylabel("Score (%)")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle(f"Accuracy and macro-F1 across modes (window = {window_size})", y=1.02)
    _save(fig, path)


def plot_learning_curves(all_results: Dict, modes, setup: str, path):
    """Loss (top row) and accuracy (bottom row) per mode for one setup."""
    fig, axes = plt.subplots(2, len(modes), figsize=(4.2 * len(modes), 7.0))
    for col, (mode_id, mode_name) in enumerate(modes):
        res = all_results.get((mode_id, setup))
        if res is None:
            axes[0, col].set_visible(False)
            axes[1, col].set_visible(False)
            continue
        h = res["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax = axes[0, col]
        ax.plot(ep, h["train_loss"], label="Training loss", linewidth=1.6)
        ax.plot(ep, h["val_loss"], label="Validation loss", linewidth=1.6)
        ax.set_title(f"{_short(mode_name)}: {setup}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.25)
        ax = axes[1, col]
        ax.plot(ep, np.array(h["train_acc"]) * 100, label="Training accuracy", linewidth=1.6)
        ax.plot(ep, np.array(h["val_acc"]) * 100, label="Validation accuracy", linewidth=1.6)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
        if col == 0:
            axes[0, col].legend(fontsize=8)
            axes[1, col].legend(fontsize=8)
    fig.suptitle(f"Loss and accuracy curves: {setup}", y=1.02)
    _save(fig, path)


def plot_training_dynamics_grid(all_results: Dict, modes, setups, path):
    """Train/val loss with validation macro-F1 (dashed, right axis) for every experiment."""
    fig, axes = plt.subplots(len(setups), len(modes), figsize=(17, 10), squeeze=False)
    for row, setup in enumerate(setups):
        for col, (mode_id, mode_name) in enumerate(modes):
            ax = axes[row, col]
            res = all_results.get((mode_id, setup))
            if res is None:
                ax.set_visible(False)
                continue
            h = res["history"]
            ep = np.arange(1, len(h["train_loss"]) + 1)
            ax.plot(ep, h["train_loss"], label="Train loss", linewidth=1.2)
            ax.plot(ep, h["val_loss"], label="Val loss", linewidth=1.2)
            ax2 = ax.twinx()
            ax2.plot(ep, h["val_f1"], color="#2ca02c", linestyle="--", linewidth=1.2, label="Val macro-F1")
            ax2.set_ylim(0, 1.02)
            ax.set_title(f"{setup} · {_short(mode_name)}", fontsize=10)
            ax.grid(alpha=0.25)
            if col == 0:
                ax.set_ylabel("Loss")
            if row == len(setups) - 1:
                ax.set_xlabel("Epoch")
            if row == 0 and col == 0:
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, fontsize=7)
    fig.suptitle("Training dynamics: all experiments", y=1.0)
    _save(fig, path)


def plot_top_features(ranking, path, top_n: int = 20, title: str = "Top chi-square ranked features"):
    top = ranking.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"], top["chi2_score"])
    ax.set_xlabel("Chi-square score")
    ax.set_title(title)
    _save(fig, path)


def plot_metric_bars(names: Sequence[str], accuracy, macro_f1, title: str, path):
    fig, ax = plt.subplots(figsize=(12, 6))
    x, w = np.arange(len(names)), 0.36
    ax.bar(x - w / 2, accuracy, w, label="Accuracy")
    ax.bar(x + w / 2, macro_f1, w, label="Macro-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    _save(fig, path)
