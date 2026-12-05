#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

ARRAY_JOB="$(sbatch --parsable farmshare/submit_weight_regression_partial_unfreeze_dec4.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${ARRAY_JOB}" farmshare/submit_weight_regression_partial_unfreeze_summary_dec4.sbatch)"

cat > farmshare/last_weight_regression_partial_unfreeze_jobs.txt <<EOF
array=${ARRAY_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted five-run partial-unfreezing array: ${ARRAY_JOB}"
echo "Submitted dependent summary job: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${ARRAY_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
