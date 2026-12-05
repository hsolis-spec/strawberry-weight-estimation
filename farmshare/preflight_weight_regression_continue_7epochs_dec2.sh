#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON="${PYTHON:-${ROOT}/.venv_weight_regression/bin/python}"
DATASET_ROOT="${DATASET_ROOT:-reports/weight_regression_experiment_nov30/prepared_datasets}"
SOURCE_ROOT="${SOURCE_ROOT:-runs/weight_regression_14x3_dec1}"
export DATASET_ROOT SOURCE_ROOT

[[ -x "${PYTHON}" ]] || { echo "PRECHECK FAILED: missing ${PYTHON}" >&2; exit 1; }
required=(
  "${DATASET_ROOT}/canonical_samples.csv"
  "${DATASET_ROOT}/canonical_observations.csv"
  "${DATASET_ROOT}/weight_regression_14_experiment_matrix.csv"
  "${SOURCE_ROOT}/feature_cache/convnext_tiny.pt"
  "${SOURCE_ROOT}/feature_cache/dinov2_vits14.pt"
  "weight_estimation_models/weight_track_regression.py"
  "weight_estimation_models/train_weight_track_regression_cached.py"
  "weight_estimation_models/continue_weight_track_regression_cached.py"
  "weight_estimation_models/summarize_weight_regression_screen.py"
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "PRECHECK FAILED: missing or empty ${path}" >&2; exit 1; }
done

"${PYTHON}" - <<'PY'
import os
from pathlib import Path

import pandas as pd
import torch

dataset = Path(os.environ["DATASET_ROOT"])
source = Path(os.environ["SOURCE_ROOT"])
samples = pd.read_csv(dataset / "canonical_samples.csv")
observations = pd.read_csv(dataset / "canonical_observations.csv")
matrix = pd.read_csv(dataset / "weight_regression_14_experiment_matrix.csv")
assert len(samples) == 492 and samples.sample_id.nunique() == 492
assert len(observations) == 24816 and observations.observation_id.nunique() == 24816
assert len(matrix) == 14

architectures = ("convnext_tiny", "dinov2_vits14")
regime_folders = sorted((dataset / "regimes").glob("regime_*"))
assert len(regime_folders) == 7
for architecture in architectures:
    cache = torch.load(
        source / "feature_cache" / f"{architecture}.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert cache["architecture"] == architecture
    assert len(cache["observation_ids"]) == 24816
    for regime in regime_folders:
        run = source / "models" / architecture / regime.name
        checkpoints = sorted(run.glob("checkpoint_epoch_*.pt"))
        assert len(checkpoints) == 3, (architecture, regime.name, len(checkpoints))
        assert (run / "COMPLETED").is_file()
        checkpoint = torch.load(
            run / "checkpoint_epoch_003.pt", map_location="cpu", weights_only=False
        )
        assert checkpoint["epoch"] == 3
        assert checkpoint["architecture"] == architecture
        assert checkpoint["regime"] == regime.name
        assert "optimizer_state_dict" not in checkpoint
        source_args = checkpoint["run_config"]["args"]
        assert source_args["batch_size"] == 8
        assert source_args["learning_rate"] == 0.0003
        assert source_args["weight_decay"] == 0.0001
        assert source_args["dropout"] == 0.3
        assert source_args["gradient_clip_norm"] == 1.0

print("Dataset: 492 berries and 24,816 observations")
print("Source run: 14 completed runs with epochs 1-3 intact")
print("Expected transition: epoch 4 starts fresh AdamW state; epochs 4-10 save it")
print("torch", torch.__version__)
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/weight_track_regression.py \
  weight_estimation_models/train_weight_track_regression_cached.py \
  weight_estimation_models/continue_weight_track_regression_cached.py \
  weight_estimation_models/summarize_weight_regression_screen.py

"${PYTHON}" weight_estimation_models/continue_weight_track_regression_cached.py --help >/dev/null

echo "PRECHECK PASSED: all 14 runs are ready to continue from epoch 3 through epoch 10."
