"""Training loops.

`train_model` is used for every CNN-BiLSTM experiment and for the CNN-only /
BiLSTM-only ablations: class-weighted cross-entropy, Adam, ReduceLROnPlateau and
early stopping on validation macro-F1, with the best-validation weights restored
before the single test evaluation.
"""

import logging
import random
import time
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .config import SEED, TrainConfig
from .metrics import basic_metrics, full_metrics
from .models import count_parameters
from .utils import get_device, set_global_seed

logger = logging.getLogger("evcs_ids")


class WindowDataset(Dataset):
    """Windows of shape (N, time, features) served as (features, time) for Conv1d."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32)).permute(0, 2, 1).contiguous()
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loaders(X_tr, y_tr, X_va, y_va, X_te, y_te, batch_size: int, loader_seed: int):
    generator = torch.Generator()
    generator.manual_seed(loader_seed)
    common = dict(batch_size=batch_size, worker_init_fn=_seed_worker)
    return (
        DataLoader(WindowDataset(X_tr, y_tr), shuffle=True, generator=generator, **common),
        DataLoader(WindowDataset(X_va, y_va), shuffle=False, **common),
        DataLoader(WindowDataset(X_te, y_te), shuffle=False, **common),
    )


def class_weights(y: np.ndarray, n_classes: int, device) -> torch.Tensor:
    """Inverse-frequency weights w_c = N / (K * n_c)."""
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=device)


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    probs, truth = [], []
    for xb, yb in loader:
        probs.append(torch.softmax(model(xb.to(device)), dim=-1).cpu().numpy())
        truth.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(truth)


def _epoch_header():
    return (f"  {'Epoch':>9}  {'Train loss':>10}  {'Train acc':>9}  {'Val loss':>9}  "
            f"{'Val acc':>8}  {'Val F1':>7}  {'LR':>9}")


def train_model(model: nn.Module, X_tr, y_tr, X_va, y_va, X_te, y_te,
                label_names: Sequence[str], cfg: TrainConfig = TrainConfig(),
                loader_seed: int = SEED, reseed: Optional[int] = None,
                verbose: bool = True, log_every: int = 5, device=None) -> Dict:
    """Train `model`, restore the best-validation weights and evaluate on the test set.

    Parameters
    ----------
    loader_seed : seed of the training DataLoader shuffle generator.
    reseed      : if given, call `set_global_seed(reseed)` before training starts
                  (after the model has been built).

    Returns a dict with all test metrics (see `metrics.full_metrics`), the training
    history, `y_true`, `y_pred`, `y_prob`, `label_names`, `train_time_sec`,
    `n_params` and `best_epoch`. The trained model is stored under `model`.
    """
    if reseed is not None:
        set_global_seed(reseed)
    device = device or get_device()
    model = model.to(device)
    n_classes = len(label_names)

    criterion = nn.CrossEntropyLoss(weight=class_weights(y_tr, n_classes, device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=cfg.lr_factor, patience=cfg.lr_patience)
    tr_loader, va_loader, te_loader = make_loaders(
        X_tr, y_tr, X_va, y_va, X_te, y_te, cfg.batch_size, loader_seed)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}
    best_f1, best_state, bad_epochs = -1.0, None, 0
    if verbose:
        logger.info(_epoch_header())

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss, run_correct, n_seen = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * len(yb)
            run_correct += (logits.argmax(dim=1) == yb).sum().item()
            n_seen += len(yb)

        model.eval()
        v_loss, v_correct, v_n, v_pred, v_true = 0.0, 0, 0, [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                xb_d, yb_d = xb.to(device), yb.to(device)
                logits = model(xb_d)
                preds = logits.argmax(dim=1)
                v_loss += criterion(logits, yb_d).item() * len(yb_d)
                v_correct += (preds == yb_d).sum().item()
                v_n += len(yb_d)
                v_pred.append(preds.cpu().numpy())
                v_true.append(yb.numpy())
        _, _, val_f1, _ = precision_recall_fscore_support(
            np.concatenate(v_true), np.concatenate(v_pred), average="macro", zero_division=0)

        history["train_loss"].append(run_loss / n_seen)
        history["train_acc"].append(run_correct / n_seen)
        history["val_loss"].append(v_loss / v_n)
        history["val_acc"].append(v_correct / v_n)
        history["val_f1"].append(val_f1)
        scheduler.step(val_f1)

        improved = val_f1 > best_f1 + cfg.min_delta
        if improved:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and (epoch == 1 or epoch % log_every == 0 or improved
                        or bad_epochs == cfg.patience or epoch == cfg.epochs):
            logger.info(f"  {epoch:>4}/{cfg.epochs:<4}  {history['train_loss'][-1]:>10.4f}  "
                        f"{history['train_acc'][-1] * 100:>8.2f}%  {history['val_loss'][-1]:>9.4f}  "
                        f"{history['val_acc'][-1] * 100:>7.2f}%  {val_f1:>7.4f}  "
                        f"{optimizer.param_groups[0]['lr']:>9.2e}{' *' if improved else ''}")
        if bad_epochs >= cfg.patience:
            if verbose:
                logger.info(f"  Early stopping at epoch {epoch} (best val F1 {best_f1:.4f})")
            break

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    y_prob, y_true = predict_proba(model, te_loader, device)
    y_pred = y_prob.argmax(axis=1)

    result = full_metrics(y_true, y_pred, y_prob, label_names)
    result.update({
        "train_time_sec": float(train_time),
        "n_params": int(count_parameters(model)),
        "best_epoch": int(np.argmax(history["val_f1"])) + 1,
        "history": history,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
        "y_prob": y_prob.tolist(),
        "label_names": list(label_names),
        "model": model,
    })
    return result


# --------------------------------------------------------------------------- #
# Plain baseline trainer (binary mode B-D architecture comparison)
# --------------------------------------------------------------------------- #

def train_plain_baseline(model: nn.Module, X_tr, y_tr, X_va, y_va, X_te, y_te,
                         cfg: TrainConfig = TrainConfig(), name: str = "", device=None) -> Dict:
    """Unweighted cross-entropy, Adam, early stopping on validation loss, no LR schedule.

    Inputs are fed as (batch, time, features). Returns `basic_metrics` on the test set.
    """
    device = device or get_device()
    model = model.to(device)

    def loader(X, y, shuffle):
        ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
        return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle)

    tr_loader, va_loader = loader(X_tr, y_tr, True), loader(X_va, y_va, False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    best_val_loss, best_state, bad_epochs = float("inf"), None, 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += criterion(model(xb), yb).item() * len(yb)
        val_loss /= len(y_va)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if bad_epochs >= cfg.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    logger.info(f"  {name}: {epoch + 1} epochs, {time.time() - t0:.1f}s")

    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader(X_te, y_te, False):
            preds.extend(torch.argmax(model(xb.to(device)), dim=1).cpu().numpy())
    out = basic_metrics(y_te, np.asarray(preds))
    out["test_n"] = len(y_te)
    out["model"] = model
    return out
