#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

TRAIN_JOB="$(sbatch --parsable farmshare/submit_weight_regression_gt_weighted_lr1e4_epochs21_25_dec3.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" farmshare/submit_weight_regression_gt_weighted_lr1e4_summary_dec3.sbatch)"
cat > farmshare/last_weight_regression_gt_weighted_lr1e4_jobs.txt <<EOF
training_array=${TRAIN_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted weighted LR-1e-4 epochs 21-25 array: ${TRAIN_JOB}"
echo "Submitted dependent summary: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${TRAIN_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"

