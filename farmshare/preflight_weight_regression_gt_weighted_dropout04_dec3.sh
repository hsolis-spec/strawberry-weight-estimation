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

DATASET_ROOT="reports/weight_regression_experiment_nov30/prepared_datasets"
REMOTE_MODEL_ROOT="runs/weight_regression_gt_weighted_r3_r6_10ep_dec2/models"
LOCAL_MODEL_ROOT="farmshare_results/weight_regression_gt_weighted_r3_r6_20ep_dec3/models"
if [[ -d "${REMOTE_MODEL_ROOT}" ]]; then
  MODEL_ROOT="${REMOTE_MODEL_ROOT}"
elif [[ -d "${LOCAL_MODEL_ROOT}" ]]; then
  MODEL_ROOT="${LOCAL_MODEL_ROOT}"
else
  echo "PRECHECK FAILED: completed weighted epoch-20 model root was not found" >&2
  exit 1
fi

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
import json
from pathlib import Path

import pandas as pd
import torch

model_root = Path("${MODEL_ROOT}")
cache_root = Path("${CACHE_ROOT}")
expected_regimes = {
    "regime_02_gt050_pseudo100": 2,
    "regime_03_gt050_pseudo200": 4,
    "regime_04_gt050_pseudo300": 6,
    "regime_05_gt050_pseudo379": 8,
}
required_keys = {
    "state_dict",
    "optimizer_state_dict",
    "train_generator_state",
    "torch_rng_state",
    "metrics",
    "run_config",
}

for architecture in ("convnext_tiny", "dinov2_vits14"):
    cache_path = cache_root / f"{architecture}.pt"
    assert cache_path.is_file() and cache_path.stat().st_size > 0, cache_path
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    assert cache["architecture"] == architecture
    for regime_name, gt_weight in expected_regimes.items():
        run_dir = model_root / architecture / regime_name
        checkpoint_path = run_dir / "checkpoint_epoch_020.pt"
        history_path = run_dir / "history.csv"
        for path in (checkpoint_path, history_path, run_dir / "COMPLETED", run_dir / "run_config.json"):
            assert path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}"

        history = pd.read_csv(history_path)
        assert history["epoch"].astype(int).tolist() == list(range(1, 21)), run_dir
        assert (history.loc[history["epoch"] <= 20, "dropout"] == 0.3).all(), run_dir
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 20
        assert required_keys.issubset(checkpoint), (checkpoint_path, sorted(checkpoint))
        assert checkpoint["optimizer_state_dict"]["state"], f"empty AdamW state: {checkpoint_path}"
        config = json.loads((run_dir / "run_config.json").read_text())
        assert config["ground_truth_loss_weight"] == gt_weight
        args = checkpoint["run_config"]["args"]
        assert args["learning_rate"] == 0.0003
        assert args["weight_decay"] == 0.0001
        assert args["dropout"] == 0.3
        print(f"{architecture}/{regime_name}: epoch 20 + AdamW/RNG state OK")

for path in (
    Path("weight_estimation_models/train_weight_track_regression_gt_weighted.py"),
    Path("weight_estimation_models/summarize_weight_regression_gt_weighted.py"),
):
    assert path.is_file() and path.stat().st_size > 0, path
    compile(path.read_text(), str(path), "exec")

print("All 8 weighted branches are ready for epochs 21-25 with dropout 0.4.")
PY

echo "PRECHECK PASSED"
echo "Source model root: ${MODEL_ROOT}"
echo "Feature cache: ${CACHE_ROOT}"

