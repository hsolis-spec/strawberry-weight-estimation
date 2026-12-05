#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

BUNDLE="farmshare_bundles/weight_regression_14x3_dec1.tar.gz"
CHECKSUMS="farmshare/weight_regression_14x3_inputs_dec1.sha256"
DATASET_ROOT="reports/weight_regression_experiment_nov30/prepared_datasets"
MODEL_ROOT="weight_estimation_models/model_cache/weight_regression_dec1"

required=(
  "${DATASET_ROOT}/canonical_samples.csv"
  "${DATASET_ROOT}/canonical_observations.csv"
  "${DATASET_ROOT}/weight_regression_14_experiment_matrix.csv"
  "${MODEL_ROOT}/convnext_tiny-983f1562.pth"
  "${MODEL_ROOT}/dinov2_vits14_pretrain.pth"
  "weight_estimation_models/weight_track_regression.py"
  "weight_estimation_models/cache_weight_regression_features.py"
  "weight_estimation_models/train_weight_track_regression_cached.py"
  "weight_estimation_models/summarize_weight_regression_screen.py"
  "farmshare/setup_weight_regression_env_dec1.sh"
  "farmshare/preflight_weight_regression_14x3_dec1.sh"
  "farmshare/submit_weight_regression_14x3_screen_dec1.sbatch"
  "farmshare/submit_weight_regression_14x3_summary_dec1.sbatch"
  "farmshare/submit_weight_regression_14x3_pipeline_dec1.sh"
  "FARMSHARE_WEIGHT_REGRESSION_14X3_DEC1.md"
  "output/pdf/weight_regression_experiment_engineering_decisions.pdf"
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

crop_count="$(find "${DATASET_ROOT}/crops" -type f -name '*.jpg' | wc -l | tr -d ' ')"
[[ "${crop_count}" == "24816" ]] || {
  echo "Expected 24816 crop files, found ${crop_count}" >&2
  exit 1
}

shasum -a 256 \
  "${DATASET_ROOT}/canonical_samples.csv" \
  "${DATASET_ROOT}/canonical_observations.csv" \
  "${DATASET_ROOT}/weight_regression_14_experiment_matrix.csv" \
  "${MODEL_ROOT}/convnext_tiny-983f1562.pth" \
  "${MODEL_ROOT}/dinov2_vits14_pretrain.pth" \
  > "${CHECKSUMS}"

mkdir -p farmshare_bundles
COPYFILE_DISABLE=1 tar -czf "${BUNDLE}" \
  "${DATASET_ROOT}" \
  "${MODEL_ROOT}" \
  weight_estimation_models/weight_track_regression.py \
  weight_estimation_models/cache_weight_regression_features.py \
  weight_estimation_models/train_weight_track_regression_cached.py \
  weight_estimation_models/summarize_weight_regression_screen.py \
  weight_estimation_models/WEIGHT_REGRESSION_2DAY_EXPERIMENT_PLAN.md \
  farmshare/requirements-weight-regression-dec1.txt \
  farmshare/setup_weight_regression_env_dec1.sh \
  farmshare/preflight_weight_regression_14x3_dec1.sh \
  farmshare/submit_weight_regression_14x3_screen_dec1.sbatch \
  farmshare/submit_weight_regression_14x3_summary_dec1.sbatch \
  farmshare/submit_weight_regression_14x3_pipeline_dec1.sh \
  "${CHECKSUMS}" \
  FARMSHARE_WEIGHT_REGRESSION_14X3_DEC1.md \
  output/pdf/weight_regression_experiment_engineering_decisions.pdf

echo "Built ${BUNDLE}"
du -h "${BUNDLE}"
