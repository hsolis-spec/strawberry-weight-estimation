#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

BUNDLE="farmshare_bundles/weight_regression_dropout04_epochs11_15_dec2.tar.gz"
required=(
  "weight_estimation_models/weight_track_regression.py"
  "weight_estimation_models/train_weight_track_regression_cached.py"
  "weight_estimation_models/continue_weight_track_regression_cached.py"
  "weight_estimation_models/summarize_weight_regression_screen.py"
  "farmshare/preflight_weight_regression_dropout04_epochs11_15_dec2.sh"
  "farmshare/submit_weight_regression_dropout04_epochs11_15_dec2.sbatch"
  "farmshare/submit_weight_regression_dropout04_summary_dec2.sbatch"
  "farmshare/submit_weight_regression_dropout04_pipeline_dec2.sh"
  "FARMSHARE_WEIGHT_REGRESSION_DROPOUT04_EPOCHS11_15_DEC2.md"
)
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "Missing bundle input: ${path}" >&2; exit 1; }
done

mkdir -p farmshare_bundles
COPYFILE_DISABLE=1 tar -czf "${BUNDLE}" "${required[@]}"
echo "Built ${BUNDLE}"
du -h "${BUNDLE}"
