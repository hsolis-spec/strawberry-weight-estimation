#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

TRAIN_JOB="$(sbatch --parsable farmshare/submit_weight_regression_gt_weighted_dec2.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" farmshare/submit_weight_regression_gt_weighted_summary_dec2.sbatch)"
cat > farmshare/last_weight_regression_gt_weighted_jobs.txt <<EOF
training_array=${TRAIN_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted 8-run GT-weighted array: ${TRAIN_JOB}"
echo "Submitted dependent summary: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${TRAIN_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
