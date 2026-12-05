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

REMOTE_SOURCE="runs/weight_regression_gt_weighted_r3_r6_10ep_dec2/models"
LOCAL_SOURCE="farmshare_results/weight_regression_gt_weighted_r3_r6_20ep_dec3/models"
if [[ -d "${REMOTE_SOURCE}" ]]; then
  SOURCE_ROOT="${REMOTE_SOURCE}"
elif [[ -d "${LOCAL_SOURCE}" ]]; then
  SOURCE_ROOT="${LOCAL_SOURCE}"
else
  echo "PRECHECK FAILED: weighted source model root was not found" >&2
  exit 1
fi
TARGET_ROOT="runs/weight_regression_gt_weighted_r3_r6_lr1e4_epochs21_25_dec3/models"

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
target_root = Path("${TARGET_ROOT}")
cache_root = Path("${CACHE_ROOT}")
regimes = (
    "regime_02_gt050_pseudo100",
    "regime_03_gt050_pseudo200",
    "regime_04_gt050_pseudo300",
    "regime_05_gt050_pseudo379",
)
required_keys = {
    "state_dict", "optimizer_state_dict", "train_generator_state",
    "torch_rng_state", "metrics", "run_config",
}

for architecture in ("convnext_tiny", "dinov2_vits14"):
    cache = torch.load(cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False)
    assert cache["architecture"] == architecture
    for regime in regimes:
        source = source_root / architecture / regime
        history = pd.read_csv(source / "history.csv")
        prefix = history[history["epoch"] <= 20]
        assert prefix["epoch"].astype(int).tolist() == list(range(1, 21)), source
        assert (prefix["dropout"] == 0.3).all(), source
        checkpoint_path = source / "checkpoint_epoch_020.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 20
        assert required_keys.issubset(checkpoint), checkpoint_path
        assert checkpoint["optimizer_state_dict"]["state"], checkpoint_path
        args = checkpoint["run_config"]["args"]
        assert args["learning_rate"] == 0.0003
        assert args["dropout"] == 0.3
        assert args["weight_decay"] == 0.0001
        for epoch in range(1, 21):
            for pattern in (
                "checkpoint_epoch_{epoch:03d}.pt",
                "train_predictions_epoch_{epoch:03d}.csv",
                "validation_predictions_epoch_{epoch:03d}.csv",
            ):
                path = source / pattern.format(epoch=epoch)
                assert path.is_file() and path.stat().st_size > 0, path

        target = target_root / architecture / regime
        target_history_path = target / "history.csv"
        if target_history_path.exists():
            target_history = pd.read_csv(target_history_path)
            epochs = target_history["epoch"].astype(int).tolist()
            assert epochs == list(range(1, max(epochs) + 1)), target
            continuation = target_history[target_history["epoch"] >= 21]
            if not continuation.empty:
                assert (continuation["learning_rate"] == 0.0001).all(), target
                assert (continuation["dropout"] == 0.3).all(), target
                assert (continuation["weight_decay"] == 0.0001).all(), target
        print(f"{architecture}/{regime}: epoch-20 branch source OK")

for path in (
    Path("weight_estimation_models/train_weight_track_regression_gt_weighted.py"),
    Path("weight_estimation_models/summarize_weight_regression_gt_weighted.py"),
):
    assert path.is_file() and path.stat().st_size > 0, path
    compile(path.read_text(), str(path), "exec")

print("All 8 runs are ready to branch from epoch 20 with learning rate 1e-4.")
PY

echo "PRECHECK PASSED"
echo "Source root: ${SOURCE_ROOT}"
echo "Target root: ${TARGET_ROOT}"
echo "Feature cache: ${CACHE_ROOT}"

