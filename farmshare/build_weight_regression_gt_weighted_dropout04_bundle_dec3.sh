#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
BUNDLE="farmshare_bundles/weight_regression_gt_weighted_dropout04_epochs21_25_dec3.tar.gz"

files=(
  weight_estimation_models/weight_track_regression.py
  weight_estimation_models/train_weight_track_regression_cached.py
  weight_estimation_models/train_weight_track_regression_gt_weighted.py
  weight_estimation_models/summarize_weight_regression_gt_weighted.py
  farmshare/preflight_weight_regression_gt_weighted_dropout04_dec3.sh
  farmshare/submit_weight_regression_gt_weighted_dropout04_epochs21_25_dec3.sbatch
  farmshare/submit_weight_regression_gt_weighted_dropout04_summary_dec3.sbatch
  farmshare/submit_weight_regression_gt_weighted_dropout04_pipeline_dec3.sh
  FARMSHARE_WEIGHT_REGRESSION_GT_WEIGHTED_DROPOUT04_DEC3.md
)
for path in "${files[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

mkdir -p farmshare_bundles
COPYFILE_DISABLE=1 tar -czf "${BUNDLE}" "${files[@]}"
echo "Built ${BUNDLE}"
du -h "${BUNDLE}"

