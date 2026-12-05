#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

LR5_TRAIN="$(sbatch --parsable farmshare/submit_weight_regression_gt_weighted_lr5e5_epochs26_35_dec3.sbatch)"
LR5_SUMMARY="$(sbatch --parsable --dependency="afterok:${LR5_TRAIN}" farmshare/submit_weight_regression_gt_weighted_lr5e5_summary_dec3.sbatch)"
DO04_TRAIN="$(sbatch --parsable farmshare/submit_weight_regression_gt_weighted_lr1e4_dropout04_epochs26_35_dec3.sbatch)"
DO04_SUMMARY="$(sbatch --parsable --dependency="afterok:${DO04_TRAIN}" farmshare/submit_weight_regression_gt_weighted_lr1e4_dropout04_summary_dec3.sbatch)"

cat > farmshare/last_weight_regression_gt_weighted_two_trials_epochs26_35_jobs.txt <<EOF
lr5e5_training_array=${LR5_TRAIN}
lr5e5_summary=${LR5_SUMMARY}
dropout04_training_array=${DO04_TRAIN}
dropout04_summary=${DO04_SUMMARY}
EOF

echo "Trial A LR-5e-5 training array: ${LR5_TRAIN}"
echo "Trial A summary: ${LR5_SUMMARY}"
echo "Trial B LR-1e-4/dropout-0.4 training array: ${DO04_TRAIN}"
echo "Trial B summary: ${DO04_SUMMARY}"
echo "Status:"
echo "sacct -X -j ${LR5_TRAIN},${LR5_SUMMARY},${DO04_TRAIN},${DO04_SUMMARY} --format=JobID,JobName%24,State,Elapsed,ExitCode"

