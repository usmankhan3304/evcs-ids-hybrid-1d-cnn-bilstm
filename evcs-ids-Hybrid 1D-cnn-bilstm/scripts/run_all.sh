#!/usr/bin/env bash
# Run the full study in order. Usage: bash scripts/run_all.sh [path/to/data.csv]
set -euo pipefail
DATA="${1:-data/EVSE-B-HPC-Kernel-Events-pre_processed.csv}"

python scripts/01_data_audit.py                 --data "$DATA"
python scripts/02_main_experiments.py           --data "$DATA"
python scripts/03_mode_d_audit.py               --data "$DATA"
python scripts/04_matched_size_control.py       --data "$DATA"
python scripts/05_multi_seed_robustness.py      --data "$DATA"
python scripts/06_negative_controls.py          --data "$DATA"
python scripts/07_baselines.py                  --data "$DATA"
python scripts/08_feature_selection_analysis.py --data "$DATA"
python scripts/09_checkpoint_stability.py       --data "$DATA"
