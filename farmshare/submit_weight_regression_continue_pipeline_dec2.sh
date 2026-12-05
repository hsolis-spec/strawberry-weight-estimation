#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

ARCH_JOB="$(sbatch --parsable farmshare/submit_weight_regression_continue_7epochs_dec2.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${ARCH_JOB}" farmshare/submit_weight_regression_continue_summary_dec2.sbatch)"
cat > farmshare/last_weight_regression_continue_jobs.txt <<EOF
architecture_array=${ARCH_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted 14-run continuation array: ${ARCH_JOB}"
echo "Submitted dependent ten-epoch summary: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${ARCH_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
