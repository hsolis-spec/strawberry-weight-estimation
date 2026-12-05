#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

TRAIN_JOB="$(sbatch --parsable farmshare/submit_weight_regression_gt_weighted_epochs11_20_dec3.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" farmshare/submit_weight_regression_gt_weighted_epochs20_summary_dec3.sbatch)"
cat > farmshare/last_weight_regression_gt_weighted_continue_jobs.txt <<EOF
training_array=${TRAIN_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted weighted epochs 11-20 array: ${TRAIN_JOB}"
echo "Submitted dependent 20-epoch summary: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${TRAIN_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"

