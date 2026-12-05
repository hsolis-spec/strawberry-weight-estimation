#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
BUNDLE="farmshare_bundles/weight_regression_cleaned_pseudo_12x10_dec3.tar.gz"
DATASET_ROOT="reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets"

required=(
  "${DATASET_ROOT}/canonical_samples.csv"
  "${DATASET_ROOT}/canonical_observations.csv"
  "${DATASET_ROOT}/cleaned_regime_matrix.csv"
  "${DATASET_ROOT}/pseudo_labels_removed_above_65g.csv"
  weight_estimation_models/weight_track_regression.py
  weight_estimation_models/train_weight_track_regression_cached.py
  weight_estimation_models/train_weight_track_regression_gt_weighted.py
  weight_estimation_models/train_weight_track_regression_cleaned_pseudo.py
  weight_estimation_models/summarize_weight_regression_cleaned_pseudo.py
  farmshare/preflight_weight_regression_cleaned_pseudo_12x10_dec3.sh
  farmshare/submit_weight_regression_cleaned_pseudo_12x10_dec3.sbatch
  farmshare/submit_weight_regression_cleaned_pseudo_summary_dec3.sbatch
  farmshare/submit_weight_regression_cleaned_pseudo_pipeline_dec3.sh
  FARMSHARE_WEIGHT_REGRESSION_CLEANED_PSEUDO_DEC3.md
)
for index in 00 01 02 03 04 05; do
  required+=("${DATASET_ROOT}/regimes/regime_${index}_"*/samples.csv)
done
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

mkdir -p farmshare_bundles
COPYFILE_DISABLE=1 tar -czf "${BUNDLE}" \
  "${DATASET_ROOT}/canonical_samples.csv" \
  "${DATASET_ROOT}/canonical_observations.csv" \
  "${DATASET_ROOT}/cleaned_regime_matrix.csv" \
  "${DATASET_ROOT}/pseudo_labels_removed_above_65g.csv" \
  "${DATASET_ROOT}/preparation_summary.json" \
  "${DATASET_ROOT}"/regimes/regime_*/samples.csv \
  weight_estimation_models/weight_track_regression.py \
  weight_estimation_models/train_weight_track_regression_cached.py \
  weight_estimation_models/train_weight_track_regression_gt_weighted.py \
  weight_estimation_models/train_weight_track_regression_cleaned_pseudo.py \
  weight_estimation_models/summarize_weight_regression_cleaned_pseudo.py \
  farmshare/preflight_weight_regression_cleaned_pseudo_12x10_dec3.sh \
  farmshare/submit_weight_regression_cleaned_pseudo_12x10_dec3.sbatch \
  farmshare/submit_weight_regression_cleaned_pseudo_summary_dec3.sbatch \
  farmshare/submit_weight_regression_cleaned_pseudo_pipeline_dec3.sh \
  FARMSHARE_WEIGHT_REGRESSION_CLEANED_PSEUDO_DEC3.md

echo "Built ${BUNDLE}"
shasum -a 256 "${BUNDLE}"
du -h "${BUNDLE}"
