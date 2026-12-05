#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

TRAIN_JOB="$(sbatch --parsable farmshare/submit_weight_regression_cleaned_pseudo_12x10_dec3.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" farmshare/submit_weight_regression_cleaned_pseudo_summary_dec3.sbatch)"
cat > farmshare/last_weight_regression_cleaned_pseudo_jobs.txt <<EOF
training_array=${TRAIN_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted 12-run cleaned-pseudo experiment: ${TRAIN_JOB}"
echo "Submitted dependent summary: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${TRAIN_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
