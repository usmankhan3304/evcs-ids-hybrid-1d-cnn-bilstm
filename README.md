# A Leakage-Aware Evaluation of Hybrid Deep Learning Under Temporal and Session-Based Data Partitioning
## Project description

This repository contains the code for a leakage-aware evaluation of a hybrid one-dimensional convolutional neural network and bidirectional long short-term memory (1D-CNN-BiLSTM) model for intrusion detection in electric vehicle charging station (EVCS) environments.

The experiments use host-level hardware performance counter (HPC) and kernel-event data from the publicly available **CICEVSE2024** dataset. The study examines how temporal overlap, chronological ordering, recording-session dependencies, training-data availability, and random training variation affect reported intrusion-detection performance.

The repository is intended to support reproducibility of the experiments described in the associated research manuscript. It is not a production-ready EVCS security system.

## Dataset information

**Dataset:** CICEVSE2024 — Electric Vehicle Charging Station Dataset  
**Source:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick  
**Dataset page:** <https://www.unb.ca/cic/datasets/evse-dataset-2024.html>

The experiments use the pre-processed host-level HPC and kernel-event CSV file:

```text
EVSE-B-HPC-Kernel-Events-pre_processed.csv
```

The dataset is not redistributed in this repository. Users must obtain it from the official dataset source and comply with the dataset provider's terms and conditions.

After downloading, place the CSV file in the `data/` directory:

```text
data/
└── EVSE-B-HPC-Kernel-Events-pre_processed.csv
```

The scripts accept a custom dataset path through the `--data` command-line argument.

## Code information

The implementation is organised as a Python package and a set of experiment scripts.

### Core package

The `src/evcs_ids/` package contains the shared implementation used by the experiment scripts:

| Module | Purpose |
|---|---|
| `config.py` | Experiment settings, label mappings, window size, seeds, and hyperparameters |
| `data.py` | CSV loading, preprocessing, label construction, timestamp and session analysis |
| `windowing.py` | Construction of class- and session-bounded temporal windows |
| `features.py` | Chi-square feature ranking/selection and standardisation |
| `splits.py` | Data partitioning strategies and partition preparation |
| `models.py` | CNN, BiLSTM, hybrid CNN-BiLSTM, and baseline model definitions |
| `training.py` | Model training, early stopping, and evaluation |
| `metrics.py` | Classification metrics and confidence-interval calculations |
| `reporting.py` | Result summaries and publication-oriented tables |
| `plotting.py` | Figures and training/evaluation plots |
| `cli.py` | Shared command-line arguments and data/output path handling |

### Experiment scripts

Run the scripts in numerical order where dependencies are indicated.

| Script | Purpose | Main output directory |
|---|---|---|
| `01_data_audit.py` | Audits class distributions, timestamp resets, inferred capture sessions, and window counts | `results/data_audit/` |
| `02_main_experiments.py` | Runs the main experiments across three label setups and four evaluation modes | `results/main/` |
| `03_mode_d_audit.py` | Documents the per-class Mode-D protocol and calculates metrics on the strict session-held-out subset | `results/mode_d_audit/` |
| `04_matched_size_control.py` | Compares overlapping and disjoint windows using matched per-class train, validation, and test sample counts | `results/matched_size/` |
| `05_multi_seed_robustness.py` | Runs repeated-seed experiments and calculates mean, standard deviation, and uncertainty intervals | `results/multi_seed/` |
| `06_negative_controls.py` | Performs feature-counter, single-feature, and label-permutation controls | `results/negative_controls/` |
| `07_baselines.py` | Evaluates Random Forest, CNN-only, and BiLSTM-only baselines | `results/baselines/` |
| `08_feature_selection_analysis.py` | Compares training-only feature selection, deliberately leaky full-data selection, and no-selection ablation | `results/feature_selection/` |
| `09_checkpoint_stability.py` | Examines checkpoint-selection stability across repeated seeds | `results/checkpoint_stability/` |
| `run_all.sh` | Runs the complete experiment sequence | Multiple `results/` subdirectories |

## Evaluation methodology

### Label setups

The study evaluates three classification granularities:

1. **Binary:** benign versus attack.
2. **Five-class:** benign, backdoor, cryptojacking, reconnaissance, and denial-of-service (DoS).
3. **Sixteen-class:** the detailed attack taxonomy represented in the processed dataset.

### Evaluation modes

| Mode | Window construction | Data partitioning | Main purpose |
|---|---|---|---|
| A — Overlap + random | Window size 20, stride 1 | Stratified random 70/15/15 train/validation/test split | Optimistic overlapping-window reference |
| B — Disjoint + random | Window size 20, stride 20 | Stratified random 70/15/15 split | Removes overlap between windows |
| C — Disjoint + chronological block | Window size 20, stride 20 | Per-class chronological 70/15/15 split | Also reduces temporal proximity between partitions |
| D — Session-aware | Window size 20, stride 20 | Per-class hold-out of the latest available recording session, with a within-session fallback for single-session classes | Evaluates session separation where the data permit it |

**Important limitation of Mode D:** Classes represented by only one recording session cannot be evaluated on an unseen session. For those classes, the implementation uses a within-session chronological fallback. Therefore, aggregate Mode-D results must not be described as a purely session-held-out evaluation. Script `03_mode_d_audit.py` reports the protocol used for each class and calculates strict held-out metrics after excluding fallback classes.

### Common processing and model training

The main pipeline performs the following operations:

1. Load and preprocess the dataset, including label preparation and capture-session identification.
2. Construct temporal windows without crossing class or inferred capture-session boundaries.
3. Create the train, validation, and test partitions according to the selected evaluation mode.
4. Fit chi-square feature selection on the training partition only and retain the configured top 193 features.
5. Fit feature standardisation on the training partition only, then apply the fitted transformation to validation and test data.
6. Train the CNN-BiLSTM model using class-weighted cross-entropy and Adam optimisation.
7. Use validation Macro-F1 for early stopping and checkpoint selection.
8. Evaluate the selected checkpoint on the test partition.

The principal hybrid architecture uses convolutional layers followed by a bidirectional LSTM, dropout, and a final classification layer. Exact architecture and training parameters are defined in the source code, particularly in `config.py`, `models.py`, and `training.py`.

The additional scripts provide matched-size controls, multi-seed robustness analysis, negative controls, baseline comparisons, feature-selection leakage analysis, and checkpoint-stability analysis.

## Requirements

The reported experiments were run in a Google Colab environment using Python 3.13, PyTorch 2.11.0 with CUDA 12.8, and a Tesla T4 GPU. A compatible GPU is recommended for faster execution. CPU execution may be possible but will take longer.

The code imports the following third-party Python packages:

- Python 3.13
- NumPy
- pandas
- scikit-learn
- PyTorch
- Matplotlib

The exact dependency versions should be recorded in a `requirements.txt` or environment file for the final reproducibility package. Install the project's declared dependencies from the repository root. For a package configured with `pyproject.toml`, the typical editable installation command is:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

If the repository provides a `requirements.txt`, install it first:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

For GPU execution, install a PyTorch build compatible with the CUDA version and GPU environment. Refer to the official PyTorch installation selector: <https://pytorch.org/get-started/locally/>.

## Installation and repository setup

Clone the repository:

```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>
```

The expected repository layout is:

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── src/
│   └── evcs_ids/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── windowing.py
│       ├── features.py
│       ├── splits.py
│       ├── models.py
│       ├── training.py
│       ├── metrics.py
│       ├── reporting.py
│       ├── plotting.py
│       └── cli.py
├── scripts/
│   ├── 01_data_audit.py
│   ├── 02_main_experiments.py
│   ├── 03_mode_d_audit.py
│   ├── 04_matched_size_control.py
│   ├── 05_multi_seed_robustness.py
│   ├── 06_negative_controls.py
│   ├── 07_baselines.py
│   ├── 08_feature_selection_analysis.py
│   ├── 09_checkpoint_stability.py
│   └── run_all.sh
├── data/
└── results/
```

The `src/evcs_ids/` package and project installation metadata (`pyproject.toml` or equivalent) are required by the scripts. The experiment scripts import modules from `evcs_ids`; the scripts alone are not a complete runnable package.

## Usage instructions

### 1. Run the data audit

From the repository root:

```bash
python scripts/01_data_audit.py \
  --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
```

This creates class-distribution, session-detection, and window-count audit files under `results/data_audit/`.

### 2. Run the main experiments

```bash
python scripts/02_main_experiments.py \
  --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
```

This runs the 12 main experiments (three label setups × four evaluation modes) and saves summaries, per-class reports, feature rankings, and figures under `results/main/`.

### 3. Run the additional analyses

Run the remaining scripts in order:

```bash
python scripts/03_mode_d_audit.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
python scripts/04_matched_size_control.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
python scripts/05_multi_seed_robustness.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
python scripts/06_negative_controls.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
python scripts/07_baselines.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
python scripts/08_feature_selection_analysis.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
python scripts/09_checkpoint_stability.py --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv
```

Scripts `03_mode_d_audit.py`, `05_multi_seed_robustness.py`, and `06_negative_controls.py` use outputs produced by the main experiment script. Run `02_main_experiments.py` before those analyses.

### 4. Run the full pipeline

The shell script runs all experiment scripts in sequence:

```bash
bash scripts/run_all.sh
```

To specify a different CSV path:

```bash
bash scripts/run_all.sh /path/to/EVSE-B-HPC-Kernel-Events-pre_processed.csv
```

### 5. Smoke test

Training scripts support an epoch limit through `--epochs`. For example:

```bash
python scripts/02_main_experiments.py \
  --data data/EVSE-B-HPC-Kernel-Events-pre_processed.csv \
  --epochs 1
```

This is only a quick execution check and does not reproduce the reported study results.

## Outputs

Each experiment writes machine-readable CSV/JSON summaries and, where applicable, figures and text reports to its corresponding subdirectory under `results/`. The results directory is generated by the scripts and is not required as an input.

Examples include:

- Class distributions and session audits.
- Main experiment comparison tables and per-class reports.
- Strict session-held-out metrics.
- Matched-size partition audits and results.
- Multi-seed raw results, summary statistics, and confidence intervals.
- Negative-control and baseline comparison tables.
- Feature-selection rankings and leakage-control comparisons.
- Checkpoint-selection stability summaries.

## Reproducibility notes

- The main experiment script sets a global random seed before running the sequence of 12 experiments. Run order is therefore relevant to reproducing the same sequence.
- The multi-seed analysis uses seeds 42–51 and reuses each fixed data partition across seeds. This isolates training randomness (such as initialisation, dropout, and batch order) from changes in the partition.
- The scripts use deterministic settings where supported. Exact numerical results may still vary across hardware, operating systems, CUDA versions, and library versions.
- Keep the dataset file unchanged when comparing results. Record its source, version, and checksum in any reproduction report.
- Do not interpret the high scores from overlapping random evaluation as evidence of deployment-level generalisation without considering the stricter evaluation protocols and their test-set sizes.


## Google Colab Notebook

The complete experimental pipeline can also be executed
using Google Colab.

Open the Google Colab Notebook : https://colab.research.google.com/drive/1jSY-Cv31H1RijRGzy1E-6mEDVyQDzvN_]

The notebook provides instructions for environment setup,
dataset loading, and execution of the experimental scripts.



## Citation

If you use this code or reproduce the experiments, please cite the associated research manuscript:

> Khan, U., Javed, A., Alduailij, M., Ali, S., Jan, S., and Kamal, S. “Leakage-Aware Assessment of Hybrid Deep Learning for Electric Vehicle Charging Station Cybersecurity Under Temporal and Session-Based Data Partitioning.” Manuscript submitted for publication.

Please also cite the CICEVSE2024 dataset according to the citation instructions provided on its official dataset page.

## License and contributions


**Contributions:** For questions, bug reports, or proposed improvements, contact the corresponding authors. Before submitting changes, describe the proposed modification and its effect on the experimental protocol. Changes that affect data preprocessing, partitioning, feature selection, model training, or evaluation should be documented so that results remain traceable and reproducible.
