#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

PYTHON="${ROOT}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || {
  echo "PRECHECK FAILED: missing ${PYTHON}" >&2
  echo "Run: bash farmshare/setup_weight_regression_env_dec1.sh" >&2
  exit 1
}

required=(
  "reports/weight_regression_experiment_nov30/prepared_datasets/canonical_observations.csv"
  "reports/weight_regression_experiment_nov30/prepared_datasets/regimes/regime_00_gt050_pseudo000/samples.csv"
  "reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets/canonical_observations.csv"
  "reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets/regimes/regime_00_gt050_pseudo000/samples.csv"
  "weight_estimation_models/model_cache/weight_regression_dec1/convnext_tiny-983f1562.pth"
  "weight_estimation_models/model_cache/weight_regression_dec1/dinov2_vits14_pretrain.pth"
  "runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3/models/convnext_tiny/regime_00_gt050_pseudo000/checkpoint_epoch_007.pt"
  "runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3/models/dinov2_vits14/regime_00_gt050_pseudo000/checkpoint_epoch_003.pt"
  "farmshare_results/weight_regression_14x15_dropout04_dec2/models/convnext_tiny/regime_00_gt050_pseudo000/checkpoint_epoch_014.pt"
  "weight_estimation_models/train_weight_track_regression_partial_unfreeze.py"
  "weight_estimation_models/summarize_weight_regression_partial_unfreeze.py"
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "PRECHECK FAILED: missing or empty ${path}" >&2; exit 1; }
done

crop_count="$(find reports/weight_regression_experiment_nov30/prepared_datasets/crops -type f -name '*.jpg' | wc -l | tr -d ' ')"
[[ "${crop_count}" == "24816" ]] || {
  echo "PRECHECK FAILED: expected 24816 crop images, found ${crop_count}" >&2
  exit 1
}

"${PYTHON}" - <<'PY'
import timm
import torch
import torchvision

assert tuple(int(value) for value in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)
print("Environment:", torch.__version__, torchvision.__version__, timm.__version__)
print("CUDA build:", torch.version.cuda)
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/train_weight_track_regression_partial_unfreeze.py \
  weight_estimation_models/summarize_weight_regression_partial_unfreeze.py

"${PYTHON}" weight_estimation_models/train_weight_track_regression_partial_unfreeze.py \
  --preflight-only \
  --device cpu

echo "PRECHECK PASSED: submit the five-run partial-unfreezing pipeline."
