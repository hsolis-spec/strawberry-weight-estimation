#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON="${ROOT}/.venv_weight_regression/bin/python"
DATASET_ROOT="reports/weight_regression_experiment_nov30/prepared_datasets"
MODEL_ROOT="weight_estimation_models/model_cache/weight_regression_dec1"

[[ -x "${PYTHON}" ]] || { echo "PRECHECK FAILED: missing ${PYTHON}" >&2; exit 1; }
required=(
  "${DATASET_ROOT}/canonical_samples.csv"
  "${DATASET_ROOT}/canonical_observations.csv"
  "${DATASET_ROOT}/weight_regression_14_experiment_matrix.csv"
  "${MODEL_ROOT}/convnext_tiny-983f1562.pth"
  "${MODEL_ROOT}/dinov2_vits14_pretrain.pth"
  "weight_estimation_models/cache_weight_regression_features.py"
  "weight_estimation_models/train_weight_track_regression_cached.py"
  "weight_estimation_models/summarize_weight_regression_screen.py"
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "PRECHECK FAILED: missing or empty ${path}" >&2; exit 1; }
done

if [[ -s farmshare/weight_regression_14x3_inputs_dec1.sha256 ]]; then
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c farmshare/weight_regression_14x3_inputs_dec1.sha256
  else
    shasum -a 256 -c farmshare/weight_regression_14x3_inputs_dec1.sha256
  fi
fi

crop_count="$(find "${DATASET_ROOT}/crops" -type f -name '*.jpg' | wc -l | tr -d ' ')"
[[ "${crop_count}" == "24816" ]] || {
  echo "PRECHECK FAILED: expected 24816 crops, found ${crop_count}" >&2
  exit 1
}

"${PYTHON}" - <<'PY'
import pandas as pd
import torch
import torchvision
import timm
from pathlib import Path

root = Path("reports/weight_regression_experiment_nov30/prepared_datasets")
samples = pd.read_csv(root / "canonical_samples.csv")
observations = pd.read_csv(root / "canonical_observations.csv")
matrix = pd.read_csv(root / "weight_regression_14_experiment_matrix.csv")
assert len(samples) == 492 and samples.sample_id.nunique() == 492
assert len(observations) == 24816 and observations.observation_id.nunique() == 24816
assert len(matrix) == 14
assert matrix.augmented_train_instances.tolist() == [120,240,360,600,840,1029,1029] * 2
print("torch", torch.__version__, "torchvision", torchvision.__version__, "timm", timm.__version__)
print("dataset counts and 14-run matrix: OK")
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/weight_track_regression.py \
  weight_estimation_models/cache_weight_regression_features.py \
  weight_estimation_models/train_weight_track_regression_cached.py \
  weight_estimation_models/summarize_weight_regression_screen.py

"${PYTHON}" weight_estimation_models/cache_weight_regression_features.py \
  --architecture convnext_tiny --preflight-only --num-workers 0
"${PYTHON}" weight_estimation_models/cache_weight_regression_features.py \
  --architecture dinov2_vits14 --preflight-only --num-workers 0

echo "PRECHECK PASSED: the 14-run weight-regression screen is ready to submit."
