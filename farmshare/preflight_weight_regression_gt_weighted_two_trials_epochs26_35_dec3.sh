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

SOURCE_ROOT="runs/weight_regression_gt_weighted_r3_r6_lr1e4_epochs21_25_dec3/models"
if [[ ! -d "${SOURCE_ROOT}" ]]; then
  echo "PRECHECK FAILED: epoch-25 LR-1e-4 source root was not found: ${SOURCE_ROOT}" >&2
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
from pathlib import Path

import pandas as pd
import torch

source_root = Path("${SOURCE_ROOT}")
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
        assert history["epoch"].astype(int).tolist() == list(range(1, 26)), source
        early = history[history["epoch"] <= 20]
        late = history[history["epoch"] >= 21]
        assert (early["learning_rate"] == 0.0003).all(), source
        assert (late["learning_rate"] == 0.0001).all(), source
        assert (history["dropout"] == 0.3).all(), source
        assert (history["weight_decay"] == 0.0001).all(), source

        checkpoint_path = source / "checkpoint_epoch_025.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert checkpoint["epoch"] == 25
        assert required_keys.issubset(checkpoint), checkpoint_path
        assert checkpoint["optimizer_state_dict"]["state"], checkpoint_path
        args = checkpoint["run_config"]["args"]
        assert args["learning_rate"] == 0.0001
        assert args["dropout"] == 0.3
        assert args["weight_decay"] == 0.0001

        for epoch in range(1, 26):
            for pattern in (
                "checkpoint_epoch_{epoch:03d}.pt",
                "train_predictions_epoch_{epoch:03d}.csv",
                "validation_predictions_epoch_{epoch:03d}.csv",
            ):
                path = source / pattern.format(epoch=epoch)
                assert path.is_file() and path.stat().st_size > 0, path
        print(f"{architecture}/{regime}: exact epoch-25 AdamW/RNG source OK")

for path in (
    Path("weight_estimation_models/train_weight_track_regression_gt_weighted.py"),
    Path("weight_estimation_models/summarize_weight_regression_gt_weighted.py"),
):
    assert path.is_file() and path.stat().st_size > 0, path
    compile(path.read_text(), str(path), "exec")

print("All 8 source runs are ready for both controlled epoch-26-to-35 forks.")
PY

echo "PRECHECK PASSED"
echo "Source root: ${SOURCE_ROOT}"
echo "Feature cache: ${CACHE_ROOT}"

