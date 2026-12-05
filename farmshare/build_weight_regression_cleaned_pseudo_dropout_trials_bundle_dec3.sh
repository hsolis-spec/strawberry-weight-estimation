#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
BUNDLE="farmshare_bundles/weight_regression_cleaned_pseudo_dropout_trials_dec3.tar.gz"
DATASET_ROOT="reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets"

files=(
  "${DATASET_ROOT}/canonical_samples.csv"
  "${DATASET_ROOT}/canonical_observations.csv"
  "${DATASET_ROOT}/cleaned_regime_matrix.csv"
  "${DATASET_ROOT}/pseudo_labels_removed_above_65g.csv"
  "${DATASET_ROOT}/preparation_summary.json"
  weight_estimation_models/weight_track_regression.py
  weight_estimation_models/train_weight_track_regression_cached.py
  weight_estimation_models/train_weight_track_regression_gt_weighted.py
  weight_estimation_models/train_weight_track_regression_cleaned_pseudo.py
  weight_estimation_models/summarize_weight_regression_cleaned_pseudo.py
  farmshare/preflight_weight_regression_cleaned_pseudo_dropout04_fresh_dec3.sh
  farmshare/submit_weight_regression_cleaned_pseudo_dropout04_fresh_dec3.sbatch
  farmshare/submit_weight_regression_cleaned_pseudo_dropout04_fresh_summary_dec3.sbatch
  farmshare/submit_weight_regression_cleaned_pseudo_dropout04_fresh_pipeline_dec3.sh
  farmshare/preflight_weight_regression_cleaned_pseudo_dropout05_continue_dec3.sh
  farmshare/submit_weight_regression_cleaned_pseudo_dropout05_continue_dec3.sbatch
  farmshare/submit_weight_regression_cleaned_pseudo_dropout05_continue_summary_dec3.sbatch
  farmshare/submit_weight_regression_cleaned_pseudo_dropout05_continue_pipeline_dec3.sh
  FARMSHARE_WEIGHT_REGRESSION_CLEANED_PSEUDO_DROPOUT_TRIALS_DEC3.md
)
for index in 00 01 02 03 04 05; do
  files+=("${DATASET_ROOT}/regimes/regime_${index}_"*/samples.csv)
done
for path in "${files[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

mkdir -p farmshare_bundles
COPYFILE_DISABLE=1 tar -czf "${BUNDLE}" "${files[@]}"
echo "Built ${BUNDLE}"
shasum -a 256 "${BUNDLE}"
du -h "${BUNDLE}"
