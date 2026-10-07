# Leakage-Aware 1D-CNN + BiLSTM Intrusion Detection for EV Charging Stations

Multi-class intrusion detection for Electric Vehicle Charging Stations (EVCS) using the
**host-level Hardware Performance Counter (HPC) and kernel-event data** of the
[CICEVSE2024](https://www.unb.ca/cic/datasets/evse-dataset-2024.html) dataset, with an evaluation
protocol designed to expose and control data leakage.

**Authors:** 
 Usman Khan, uka3304@gmail.com
 Dr. Abqa Javed, abqa.javed@uet.edu.pk
Department of Computer Science, University of Engineering and Technology, Lahore

---

## Highlights

- **Hybrid 1D-CNN + BiLSTM** (≈330K parameters) on 20-step windows of HPC / kernel-event counters.
- **Three label granularities:** binary (benign vs attack), 5-class (benign, backdoor, cryptojacking,
  recon, DoS) and the full 16-class taxonomy.
- **Four evaluation modes** that progressively remove leakage sources:

  | Mode | Windows | Split | Controls |
  |------|---------|-------|----------|
  | A: Overlap + Random | stride 1 (overlapping) | stratified random 70/15/15 | none (optimistic reference) |
  | B: Disjoint + Random | stride 20 | stratified random 70/15/15 | window overlap |
  | C: Disjoint + Block | stride 20 | per-class chronological 70/15/15 | overlap + temporal proximity |
  | D: Session-aware | stride 20 | per-class hold-out of the latest recording session | overlap + temporal + session |

- ** preprocessing in every run:** windows never cross a class or capture-session boundary,
  chi-square feature selection (top 193 features) and standardisation are fitted on the training split only.

## Pipeline

```
raw CSV ─► clean labels, derive session ids, drop metadata & constant columns (280 features)
        ─► sliding windows inside each (class, session) group
        ─► train / validation / test split (mode A, B, C or D)
        ─► chi-square top-193 selection      (fit on train)
        ─► standardisation                    (fit on train)
        ─► CNN-BiLSTM training, early stopping on validation macro-F1
        ─► single evaluation on the test split
```

**Model.** Conv1d(64) → Conv1d(128) (BatchNorm + ReLU) → MaxPool(2) → BiLSTM(128) → last time step →
Dropout(0.3) → Linear.
**Training.** Class-weighted cross-entropy, Adam (lr 1e-3), batch 64, ReduceLROnPlateau (factor 0.5,
patience 5), early stopping (patience 10) on validation macro-F1, best-validation weights restored.

## Repository structure

```
├── src/evcs_ids/           Python package
│   ├── config.py           constants, label maps, hyper-parameters
│   ├── data.py             loading, cleaning, session ids, label encoding
│   ├── windowing.py        class- and session-bounded sliding windows
│   ├── features.py         train-only chi-square selection, standardisation
│   ├── splits.py           split strategies A-D and the partition builder
│   ├── models.py           CNN-BiLSTM and baseline architectures
│   ├── training.py         training loop and evaluation
│   ├── metrics.py          metrics, Wilson and t confidence intervals
│   ├── reporting.py        result tables and text reports
│   ├── plotting.py         figures
│   └── cli.py              shared command-line options
├── scripts/                one script per experiment (run in numeric order)
├── notebooks/run_in_colab.ipynb   runs the scripts on a Colab GPU
├── tests/                  fast pipeline tests on synthetic data
├── data/                   put the dataset here (not tracked by git)
└── results/                generated outputs (not tracked by git)
```

## Installation

```bash
git clone https://github.com/<your-username>/evcs-ids-cnn-bilstm.git
cd evcs-ids-cnn-bilstm
pip install -e .            # or: pip install -r requirements.txt && pip install -e .
```

The reported results were produced on Google Colab with Python 3.13,  PyTorch 2.11.0+cu128, (CUDA 12.8) and a
Tesla T4 GPU. A GPU is recommended; the main study also runs on CPU, but more slowly and may be slight differences in acc.

## Data

The dataset is not redistributed here. Download `EVSE-B-HPC-Kernel-Events-pre_processed.csv` from the
[CICEVSE2024 page](https://www.unb.ca/cic/datasets/evse-dataset-2024.html) and place it in `data/`
(details in [`data/README.md`](data/README.md)).

## Usage

Every script accepts `--data <csv>` and `--out <dir>` (default `results/`); training scripts also accept
`--epochs` (use `--epochs 1` for a quick smoke test).

```bash
python scripts/01_data_audit.py          # dataset and session audit
python scripts/02_main_experiments.py    # main study: 3 setups x 4 modes = 12 runs
bash   scripts/run_all.sh                # everything, in order
```

| Script | Purpose |
|--------|---------|
| `01_data_audit.py` | Class distributions, timestamp resets, session detection, window counts |
| `02_main_experiments.py` | The 12 main experiments, comparison table, figures |
| `03_mode_d_audit.py` | Mode-D protocol per class; metrics restricted to truly session-held-out classes |
| `04_matched_size_control.py` | Overlapping windows with Mode-B sample budgets (separates overlap from data size) |
| `05_multi_seed_robustness.py` | 10 seeds per experiment, mean ± SD, t and Wilson 95% intervals |
| `06_negative_controls.py` | Counter audit, best single-feature baseline, label-permutation control |
| `07_baselines.py` | Random Forest (row-level and windowed), CNN-only and BiLSTM-only baselines |
| `08_feature_selection_analysis.py` | Train-only vs full-data chi-square, and no-selection ablation |
| `09_checkpoint_stability.py` | Stability of best-epoch selection with small validation sets |

Scripts 03, 05 and 06 read `results/main/results_summary.json`, so run `02_main_experiments.py` first.

## Results (main study, seed 42)

Test-set results of the 12 main experiments (accuracy, macro-F1 in %).

| Mode | Binary Acc / F1 | 5-class Acc / F1 | 16-class Acc / F1 | 16-class MCC |
|------|-----------------|------------------|-------------------|--------------|
| A: Overlap + Random | 100.00 / 100.00 | 100.00 / 100.00 | 99.90 / 99.69 | 0.9987 |
| B: Disjoint + Random | 100.00 / 100.00 | 100.00 / 100.00 | 86.79 / 52.08 | 0.8338 |
| C: Disjoint + Block | 100.00 / 100.00 | 100.00 / 100.00 | 75.86 / 38.16 | 0.7132 |
| D: Session-aware | 100.00 / 100.00 | 100.00 / 100.00 | 57.14 / 23.09 | 0.5155 |

Binary and 5-class detection remain perfect under every protocol, while fine-grained 16-class
identification degrades sharply once overlap, temporal proximity and session effects are removed.
Test sets in modes B-D are small (46-77 windows), so per-class scores carry high variance; see the
ten-seed and Wilson-interval analyses (`05_multi_seed_robustness.py`).

## Reproducibility

- All randomness (Python, NumPy, PyTorch CPU/CUDA) is seeded and cuDNN runs in deterministic mode.
- In `02_main_experiments.py` the seed is set once before the 12 runs, so the run order matters;
  repeated-seed analyses re-seed before every run.
- Exact numbers can still differ slightly across GPU models, CUDA and library versions.

## Known limitations


- **Partial session hold-out:** benign, backdoor and cryptojacking each have a single recording
  session, so Mode D uses a within-session chronological split for those classes
  (`03_mode_d_audit.py` reports metrics without them).
- **Small strict test sets:** modes B-D have few non-overlapping windows per class.
