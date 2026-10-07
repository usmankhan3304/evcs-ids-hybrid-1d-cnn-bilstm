"""Global constants and default hyper-parameters."""

from dataclasses import dataclass
from typing import Tuple

SEED = 42
SEEDS = list(range(42, 52))  # fixed seeds used for repeated-run analyses

WINDOW_SIZE = 20
TOP_K = 193

# A backward jump in `time` larger than this (seconds) starts a new capture session.
SESSION_GAP_SECONDS = 10

# Typos and legacy variants in the raw `Attack` column.
ATTACK_LABEL_FIXES = {
    "none": "benign",
    "serice-detection": "service-detection",
    "icmp-fragmentation_old": "icmp-fragmentation",
    "os-scan": "os-fingerprinting",
}

RECON_ATTACKS = {
    "port-scan", "vuln-scan", "syn-stealth", "aggressive-scan",
    "service-detection", "os-fingerprinting",
}
DOS_ATTACKS = {
    "icmp-flood", "push-ack-flood", "syn-flood", "tcp-flood",
    "synonymous-ip-flood", "udp-flood", "icmp-fragmentation",
}

# Metadata columns that would leak the label or are not host features.
METADATA_COLUMNS = ["time", "State", "Scenario", "Label", "interface", "attack_type", "Attack"]

TARGET_COLS = {
    "binary": "label_binary",
    "5class": "label_5",
    "16class": "attack_type_16",
}
TARGET_AND_META_COLS = ["attack_type_16", "label_binary", "label_5", "session_id"]

# Fixed class order: benign is always 0, so binary metrics treat "attack" as positive.
LABEL_ORDERS = {
    "binary": ["benign", "attack"],
    "5class": ["benign", "backdoor", "cryptojacking", "recon", "dos"],
    "16class": [
        "benign", "backdoor", "cryptojacking",
        "port-scan", "vuln-scan", "syn-stealth", "aggressive-scan",
        "service-detection", "os-fingerprinting",
        "icmp-fragmentation", "icmp-flood", "push-ack-flood", "syn-flood",
        "tcp-flood", "synonymous-ip-flood", "udp-flood",
    ],
}

# Evaluation modes: (id, display name).
MODES = [
    ("A_ovlp_random", "A: Overlap+Random"),
    ("B_disj_random", "B: Disjoint+Random"),
    ("C_disj_block", "C: Disjoint+Block"),
    ("D_session_aware", "D: Session-aware"),
]
MODE_NAMES = dict(MODES)
SETUPS = ["binary", "5class", "16class"]


@dataclass(frozen=True)
class TrainConfig:
    """Training hyper-parameters shared by every CNN-BiLSTM experiment."""

    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    conv_filters: Tuple[int, ...] = (64, 128)
    kernel_size: int = 3
    lstm_hidden: int = 128
    dropout: float = 0.3
    patience: int = 10          # early stopping on validation macro-F1
    lr_factor: float = 0.5      # ReduceLROnPlateau
    lr_patience: int = 5
    min_delta: float = 1e-4     # minimum macro-F1 gain that counts as improvement
