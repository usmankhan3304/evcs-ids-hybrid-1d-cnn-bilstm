"""Reproducibility, device selection, logging and file helpers."""

import json
import logging
import os
import random
from pathlib import Path

import numpy as np

from .config import SEED

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"


def get_logger(name: str = "evcs_ids") -> logging.Logger:
    """Return a logger that prints plain messages to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_global_seed(seed: int = SEED) -> None:
    """Fix Python, NumPy and PyTorch (CPU + CUDA) randomness and force deterministic cuDNN."""
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_environment() -> str:
    import platform

    import torch

    lines = [f"Python:  {platform.python_version()}", f"PyTorch: {torch.__version__}",
             f"Device:  {get_device()}"]
    if torch.cuda.is_available():
        lines.append(f"GPU:     {torch.cuda.get_device_name(0)}")
    return "\n".join(lines)


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj, path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)
