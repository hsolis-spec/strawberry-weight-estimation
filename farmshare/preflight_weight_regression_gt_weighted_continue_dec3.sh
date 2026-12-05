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
LOCAL_MODEL_ROOT="farmshare_results/weight_regression_gt_weighted_r3_r6_10ep_dec2/models"
if [[ -d "${REMOTE_MODEL_ROOT}" ]]; then
  MODEL_ROOT="${REMOTE_MODEL_ROOT}"
elif [[ -d "${LOCAL_MODEL_ROOT}" ]]; then
  MODEL_ROOT="${LOCAL_MODEL_ROOT}"
else
  echo "PRECHECK FAILED: completed weighted epoch-10 model root was not found" >&2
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

required=(
  "${DATASET_ROOT}/canonical_observations.csv"
  "${CACHE_ROOT}/convnext_tiny.pt"
  "${CACHE_ROOT}/dinov2_vits14.pt"
  "weight_estimation_models/weight_track_regression.py"
  "weight_estimation_models/train_weight_track_regression_cached.py"
  "weight_estimation_models/train_weight_track_regression_gt_weighted.py"
  "weight_estimation_models/summarize_weight_regression_gt_weighted.py"
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "PRECHECK FAILED: missing or empty ${path}" >&2; exit 1; }
done

"${PYTHON}" - <<PY
import json
from pathlib import Path

import pandas as pd
import torch

model_root = Path("${MODEL_ROOT}")
dataset_root = Path("${DATASET_ROOT}")
cache_root = Path("${CACHE_ROOT}")
expected_regimes = {
    "regime_02_gt050_pseudo100": 2,
    "regime_03_gt050_pseudo200": 4,
    "regime_04_gt050_pseudo300": 6,
    "regime_05_gt050_pseudo379": 8,
}
required_checkpoint_keys = {
    "state_dict",
    "optimizer_state_dict",
    "train_generator_state",
    "torch_rng_state",
    "metrics",
    "run_config",
}

for architecture in ("convnext_tiny", "dinov2_vits14"):
    cache = torch.load(cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False)
    assert cache["architecture"] == architecture
    for regime_name, gt_weight in expected_regimes.items():
        run_dir = model_root / architecture / regime_name
        checkpoint_path = run_dir / "checkpoint_epoch_010.pt"
        history_path = run_dir / "history.csv"
        completion_path = run_dir / "COMPLETED"
        for path in (checkpoint_path, history_path, completion_path, run_dir / "run_config.json"):
            assert path.is_file() and path.stat().st_size > 0, f"missing or empty: {path}"

        history = pd.read_csv(history_path)
        assert history["epoch"].tolist() == list(range(1, 11)), (run_dir, history["epoch"].tolist())
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 10, (checkpoint_path, checkpoint["epoch"])
        assert required_checkpoint_keys.issubset(checkpoint), (checkpoint_path, sorted(checkpoint))
        assert checkpoint["optimizer_state_dict"]["state"], f"empty AdamW state: {checkpoint_path}"

        args = checkpoint["run_config"]["args"]
        assert args["architecture"] == architecture
        assert args["batch_size"] == 8
        assert args["learning_rate"] == 0.0003
        assert args["weight_decay"] == 0.0001
        assert args["dropout"] == 0.3
        assert args["gradient_clip_norm"] == 1.0

        config = json.loads((run_dir / "run_config.json").read_text())
        assert config["ground_truth_loss_weight"] == gt_weight, (
            run_dir,
            config["ground_truth_loss_weight"],
        )
        print(f"{architecture}/{regime_name}: epoch 10 + AdamW/RNG state OK")

for path in (
    Path("weight_estimation_models/train_weight_track_regression_gt_weighted.py"),
    Path("weight_estimation_models/summarize_weight_regression_gt_weighted.py"),
):
    compile(path.read_text(), str(path), "exec")

print("All 8 weighted branches are safe to continue from epoch 10 through epoch 20.")
PY

echo "PRECHECK PASSED"
echo "Source model root: ${MODEL_ROOT}"
echo "Feature cache: ${CACHE_ROOT}"
