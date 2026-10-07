"""Fast checks of the data pipeline on a small synthetic dataset (no GPU, no real data)."""

import numpy as np
import pandas as pd
import pytest

from evcs_ids.config import MODES, SETUPS, TOP_K
from evcs_ids.data import encode_labels, preprocess
from evcs_ids.metrics import wilson_ci
from evcs_ids.splits import build_partition, session_aware_split_per_class
from evcs_ids.windowing import make_windows

RECON = ["port-scan", "vuln-scan", "syn-stealth", "aggressive-scan", "serice-detection", "os-scan"]
DOS = ["icmp-flood", "push-ack-flood", "syn-flood", "tcp-flood", "synonymous-ip-flood", "udp-flood",
       "icmp-fragmentation_old"]


@pytest.fixture(scope="module")
def synthetic():
    """Raw-format frame: 3 single-session classes, recon in 3 sessions, DoS in 2."""
    rng = np.random.default_rng(0)
    plan = [("none", 1, 2300), ("cryptojacking", 1, 1800), ("backdoor", 1, 1000)]
    plan += [(a, 3, 190) for a in RECON] + [(a, 2, 125) for a in DOS]
    rows = []
    for attack, n_sessions, n in plan:
        for _ in range(n_sessions):
            rows += [(5.0 + t, attack) for t in range(n // n_sessions)]
    df = pd.DataFrame(rows, columns=["time", "Attack"])
    codes = df["Attack"].astype("category").cat.codes.to_numpy()
    for j in range(30):
        df[f"f{j}"] = rng.poisson(5, len(df)) + (codes % 5) * rng.random()
    df["constant"] = 1.0
    df["text"] = rng.integers(0, 3, len(df)).astype(str)
    for c in ("State", "Scenario", "Label", "interface", "attack_type"):
        df[c] = "x"
    return df


@pytest.fixture(scope="module")
def cleaned(synthetic):
    return preprocess(synthetic)


def test_preprocess(cleaned):
    clean, features = cleaned
    assert "constant" not in features and "time" not in features and "text" in features
    assert clean["session_id"].nunique() == 3 + 6 * 3 + 7 * 2
    assert set(clean["label_5"]) == {"benign", "backdoor", "cryptojacking", "recon", "dos"}
    assert clean["attack_type_16"].nunique() == 16


def test_windows_stay_inside_class_and_session(cleaned):
    clean, features = cleaned
    w = make_windows(clean, features, "attack_type_16", 20, stride=20)
    assert w.X.shape[1:] == (20, len(features))
    assert sum(w.counts.values()) == len(w.X)


def test_binary_encoding_has_attack_as_positive():
    y, order, _ = encode_labels(np.array(["attack", "benign", "attack"]), "binary")
    assert order == ["benign", "attack"] and y.tolist() == [1, 0, 1]


def test_session_aware_split_holds_out_sessions(cleaned):
    clean, features = cleaned
    w = make_windows(clean, features, "attack_type_16", 20, stride=20)
    y, names, _ = encode_labels(w.labels, "16class")
    tr, va, te, audit = session_aware_split_per_class(y, w.sessions, names)
    assert len(set(tr) | set(va) | set(te)) == len(y)
    for row in audit:
        if row["n_sessions"] >= 2:
            cls = y == row["class_id"]
            assert not set(w.sessions[np.intersect1d(np.where(cls)[0], te)]) & \
                set(w.sessions[np.intersect1d(np.where(cls)[0], tr)])


@pytest.mark.parametrize("mode", [m for m, _ in MODES])
@pytest.mark.parametrize("setup", SETUPS)
def test_build_partition(cleaned, mode, setup):
    clean, features = cleaned
    p = build_partition(clean, features, mode, setup, verbose=False)
    assert p.X_tr.shape[2] == min(TOP_K, len(features))
    assert np.allclose(p.X_tr.reshape(-1, p.X_tr.shape[2]).mean(0), 0, atol=1e-4)
    assert len(p.y_tr) and len(p.y_va) and len(p.y_te)


def test_wilson_interval():
    lo, hi = wilson_ci(50, 100)
    assert lo < 50 < hi and round(hi - 50, 6) == round(50 - lo, 6)


def test_model_forward_shape():
    torch = pytest.importorskip("torch")
    from evcs_ids.models import CNNBiLSTM

    model = CNNBiLSTM(in_features=193, num_classes=16)
    assert model(torch.zeros(4, 193, 20)).shape == (4, 16)
    assert sum(p.numel() for p in model.parameters()) == 330_512
