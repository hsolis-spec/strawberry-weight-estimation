#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${ROOT}/farmshare_bundles"
OUTPUT="${OUTPUT_DIR}/weight_regression_partial_unfreeze_gt_only_dec4_${STAMP}.tar.gz"
mkdir -p "${OUTPUT_DIR}"

paths=(
  "weight_estimation_models/train_weight_track_regression_partial_unfreeze.py"
  "weight_estimation_models/summarize_weight_regression_partial_unfreeze.py"
  "weight_estimation_models/cache_weight_regression_features.py"
  "weight_estimation_models/weight_track_regression.py"
  "farmshare/preflight_weight_regression_partial_unfreeze_dec4.sh"
  "farmshare/submit_weight_regression_partial_unfreeze_dec4.sbatch"
  "farmshare/submit_weight_regression_partial_unfreeze_summary_dec4.sbatch"
  "farmshare/submit_weight_regression_partial_unfreeze_pipeline_dec4.sh"
  "farmshare/setup_weight_regression_env_dec1.sh"
  "farmshare/requirements-weight-regression-dec1.txt"
  "reports/weight_regression_experiment_nov30/prepared_datasets/canonical_observations.csv"
  "reports/weight_regression_experiment_nov30/prepared_datasets/regimes/regime_00_gt050_pseudo000/samples.csv"
  "reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets/canonical_observations.csv"
  "reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets/regimes/regime_00_gt050_pseudo000/samples.csv"
  "runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3/models/convnext_tiny/regime_00_gt050_pseudo000/checkpoint_epoch_007.pt"
  "runs/weight_regression_cleaned_pseudo_dropout05_epochs11_20_dec3/models/dinov2_vits14/regime_00_gt050_pseudo000/checkpoint_epoch_003.pt"
  "farmshare_results/weight_regression_14x15_dropout04_dec2/models/convnext_tiny/regime_00_gt050_pseudo000/checkpoint_epoch_014.pt"
)

for path in "${paths[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

COPYFILE_DISABLE=1 tar -czf "${OUTPUT}" "${paths[@]}"
echo "${OUTPUT}"
