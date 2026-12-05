#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
BUNDLE="farmshare_bundles/weight_regression_gt_weighted_r3_r6_10ep_dec2.tar.gz"
DATASET_ROOT="reports/weight_regression_experiment_nov30/prepared_datasets"
CACHE_ROOT="farmshare_results/weight_regression_14x3_completed_20261202/feature_cache"

required=(
  "${DATASET_ROOT}/canonical_observations.csv"
  "${CACHE_ROOT}/convnext_tiny.pt"
  "${CACHE_ROOT}/dinov2_vits14.pt"
  weight_estimation_models/weight_track_regression.py
  weight_estimation_models/train_weight_track_regression_cached.py
  weight_estimation_models/train_weight_track_regression_gt_weighted.py
  weight_estimation_models/summarize_weight_regression_gt_weighted.py
  farmshare/preflight_weight_regression_gt_weighted_dec2.sh
  farmshare/submit_weight_regression_gt_weighted_dec2.sbatch
  farmshare/submit_weight_regression_gt_weighted_summary_dec2.sbatch
  farmshare/submit_weight_regression_gt_weighted_pipeline_dec2.sh
  FARMSHARE_WEIGHT_REGRESSION_GT_WEIGHTED_DEC2.md
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

mkdir -p farmshare_bundles
COPYFILE_DISABLE=1 tar -czf "${BUNDLE}" \
  "${DATASET_ROOT}/canonical_observations.csv" \
  "${DATASET_ROOT}"/regimes/regime_02_*/samples.csv \
  "${DATASET_ROOT}"/regimes/regime_03_*/samples.csv \
  "${DATASET_ROOT}"/regimes/regime_04_*/samples.csv \
  "${DATASET_ROOT}"/regimes/regime_05_*/samples.csv \
  "${CACHE_ROOT}" \
  weight_estimation_models/weight_track_regression.py \
  weight_estimation_models/train_weight_track_regression_cached.py \
  weight_estimation_models/train_weight_track_regression_gt_weighted.py \
  weight_estimation_models/summarize_weight_regression_gt_weighted.py \
  farmshare/preflight_weight_regression_gt_weighted_dec2.sh \
  farmshare/submit_weight_regression_gt_weighted_dec2.sbatch \
  farmshare/submit_weight_regression_gt_weighted_summary_dec2.sbatch \
  farmshare/submit_weight_regression_gt_weighted_pipeline_dec2.sh \
  FARMSHARE_WEIGHT_REGRESSION_GT_WEIGHTED_DEC2.md

echo "Built ${BUNDLE}"
du -h "${BUNDLE}"
