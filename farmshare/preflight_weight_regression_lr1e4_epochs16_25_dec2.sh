#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON="${PYTHON:-${ROOT}/.venv_weight_regression/bin/python}"
DATASET_ROOT="${DATASET_ROOT:-reports/weight_regression_experiment_nov30/prepared_datasets}"
CACHE_ROOT="${CACHE_ROOT:-runs/weight_regression_14x3_dec1/feature_cache}"
SOURCE_ROOT="${SOURCE_ROOT:-runs/weight_regression_14x15_dropout04_dec2/models}"
export DATASET_ROOT CACHE_ROOT SOURCE_ROOT

[[ -x "${PYTHON}" ]] || { echo "PRECHECK FAILED: missing ${PYTHON}" >&2; exit 1; }
required=(
  "${DATASET_ROOT}/canonical_samples.csv"
  "${DATASET_ROOT}/canonical_observations.csv"
  "${DATASET_ROOT}/weight_regression_14_experiment_matrix.csv"
  "${CACHE_ROOT}/convnext_tiny.pt"
  "${CACHE_ROOT}/dinov2_vits14.pt"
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
cache_root = Path(os.environ["CACHE_ROOT"])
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
        cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False
    )
    assert cache["architecture"] == architecture
    assert len(cache["observation_ids"]) == 24816
    for regime in regime_folders:
        run = source / architecture / regime.name
        history = pd.read_csv(run / "history.csv")
        assert history["epoch"].astype(int).tolist() == list(range(1, 16))
        assert len(list(run.glob("checkpoint_epoch_*.pt"))) == 15
        assert (run / "COMPLETED").is_file()
        checkpoint = torch.load(
            run / "checkpoint_epoch_015.pt", map_location="cpu", weights_only=False
        )
        assert checkpoint["epoch"] == 15
        assert checkpoint["architecture"] == architecture
        assert checkpoint["regime"] == regime.name
        args = checkpoint["run_config"]["args"]
        assert args["dropout"] == 0.4
        assert args["learning_rate"] == 0.0003
        assert args["weight_decay"] == 0.0001
        optimizer = checkpoint["optimizer_state_dict"]
        assert optimizer["state"]
        for group in optimizer["param_groups"]:
            assert group["lr"] == 0.0003
            assert group["weight_decay"] == 0.0001
        assert "train_generator_state" in checkpoint
        assert "torch_rng_state" in checkpoint

print("Dataset: 492 berries and 24,816 observations")
print("Source branch: 14 completed dropout-0.4 runs with epochs 1-15 intact")
print("Epoch-15 AdamW and RNG states: present and valid")
print("Requested transition: learning rate 3e-4 -> 1e-4")
print("Unchanged: dropout 0.4, weight decay 1e-4, batch size 8")
print("torch", torch.__version__)
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/weight_track_regression.py \
  weight_estimation_models/train_weight_track_regression_cached.py \
  weight_estimation_models/continue_weight_track_regression_cached.py \
  weight_estimation_models/summarize_weight_regression_screen.py

"${PYTHON}" weight_estimation_models/continue_weight_track_regression_cached.py --help >/dev/null

echo "PRECHECK PASSED: all 14 dropout-branch runs are ready for epochs 16-25 at learning rate 1e-4."
