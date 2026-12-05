#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -x "${ROOT}/.venv_weight_regression/bin/python" ]]; then
  PYTHON="${ROOT}/.venv_weight_regression/bin/python"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
else
  echo "PRECHECK FAILED: no usable isolated Python environment found" >&2
  exit 1
fi

DATASET_ROOT="reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets"
SOURCE_ROOT="runs/weight_regression_cleaned_pseudo_12x10_dec3/models"
OUTPUT_ROOT="runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3"
[[ -d "${SOURCE_ROOT}" ]] || { echo "PRECHECK FAILED: missing ${SOURCE_ROOT}" >&2; exit 1; }
[[ ! -e "${OUTPUT_ROOT}" ]] || {
  echo "PRECHECK FAILED: refusing to overwrite ${OUTPUT_ROOT}" >&2
  exit 1
}

if [[ -s runs/weight_regression_14x3_dec1/feature_cache/convnext_tiny.pt && \
      -s runs/weight_regression_14x3_dec1/feature_cache/dinov2_vits14.pt ]]; then
  CACHE_ROOT="runs/weight_regression_14x3_dec1/feature_cache"
elif [[ -s farmshare_results/weight_regression_14x3_completed_20261202/feature_cache/convnext_tiny.pt && \
        -s farmshare_results/weight_regression_14x3_completed_20261202/feature_cache/dinov2_vits14.pt ]]; then
  CACHE_ROOT="farmshare_results/weight_regression_14x3_completed_20261202/feature_cache"
else
  echo "PRECHECK FAILED: frozen feature caches were not found" >&2
  exit 1
fi

"${PYTHON}" - <<PY
from pathlib import Path
import pandas as pd
import torch

source_root = Path("${SOURCE_ROOT}")
cache_root = Path("${CACHE_ROOT}")
expected_weights = {
    "regime_00_gt050_pseudo000": 1.0,
    "regime_01_gt050_pseudo050": 1.0,
    "regime_02_gt050_pseudo100": 2.0,
    "regime_03_gt050_pseudo200": 4.0,
    "regime_04_gt050_pseudo309": 6.0,
    "regime_05_gt000_pseudo359": 1.0,
}
required = {
    "state_dict", "optimizer_state_dict", "train_generator_state",
    "torch_rng_state", "metrics", "run_config",
}
for architecture in ("convnext_tiny", "dinov2_vits14"):
    cache = torch.load(cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False)
    assert cache["architecture"] == architecture
    for regime, gt_weight in expected_weights.items():
        run_dir = source_root / architecture / regime
        checkpoint_path = run_dir / "checkpoint_epoch_010.pt"
        history_path = run_dir / "history.csv"
        for path in (checkpoint_path, history_path, run_dir / "COMPLETED", run_dir / "run_config.json"):
            assert path.is_file() and path.stat().st_size > 0, path
        history = pd.read_csv(history_path)
        assert history.epoch.astype(int).tolist() == list(range(1, 11)), run_dir
        assert (history.dropout == 0.3).all(), run_dir
        assert (history.learning_rate == 0.0003).all(), run_dir
        assert (history.weight_decay == 0.0001).all(), run_dir
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 10
        assert required.issubset(checkpoint), (checkpoint_path, sorted(checkpoint))
        assert checkpoint["optimizer_state_dict"]["state"], checkpoint_path
        assert checkpoint["run_config"]["ground_truth_loss_weight"] == gt_weight
        print(f"{architecture}/{regime}: epoch 10 AdamW/RNG state OK")
print("All 12 baseline runs are ready for epochs 11-20 with dropout 0.5.")
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/train_weight_track_regression_gt_weighted.py \
  weight_estimation_models/train_weight_track_regression_cleaned_pseudo.py \
  weight_estimation_models/summarize_weight_regression_cleaned_pseudo.py

echo "PRECHECK PASSED: late-dropout-0.5 continuation is ready."
echo "Source model root: ${SOURCE_ROOT}"
echo "Feature cache: ${CACHE_ROOT}"
