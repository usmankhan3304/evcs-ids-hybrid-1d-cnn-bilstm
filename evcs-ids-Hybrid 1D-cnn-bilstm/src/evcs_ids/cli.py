"""Shared command-line plumbing for the scripts in `scripts/`."""

import argparse
from pathlib import Path

from .config import TrainConfig
from .data import load_raw, preprocess
from .utils import ensure_dir, get_logger

DEFAULT_DATA = "data/EVSE-B-HPC-Kernel-Events-pre_processed.csv"
DEFAULT_OUT = "results"


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", default=DEFAULT_DATA,
                        help=f"path to the CICEVSE2024 HPC/kernel-events CSV (default: {DEFAULT_DATA})")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help=f"root output directory (default: {DEFAULT_OUT})")
    return parser


def add_training_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs,
                        help="maximum training epochs (default: %(default)s; use 1-2 for a smoke test)")
    return parser


def training_config(args) -> TrainConfig:
    return TrainConfig(epochs=args.epochs)


def output_dir(args, name: str) -> Path:
    return ensure_dir(Path(args.out) / name)


def load_dataset(path):
    """Read and preprocess the CSV. Returns (clean frame, feature names)."""
    logger = get_logger()
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Dataset not found: {path}\nSee data/README.md for how to obtain it.")
    clean, feature_cols = preprocess(load_raw(path))
    logger.info(f"Loaded {path.name}: {len(clean):,} rows, {len(feature_cols)} candidate features, "
                f"{clean['session_id'].nunique()} sessions")
    return clean, feature_cols


def main_results_path(args) -> Path:
    return Path(args.out) / "main" / "results_summary.json"
