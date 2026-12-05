#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

ARCH_JOB="$(sbatch --parsable farmshare/submit_weight_regression_dropout04_epochs11_15_dec2.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${ARCH_JOB}" farmshare/submit_weight_regression_dropout04_summary_dec2.sbatch)"
cat > farmshare/last_weight_regression_dropout04_jobs.txt <<EOF
architecture_array=${ARCH_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted epochs 11-15 dropout-0.4 array: ${ARCH_JOB}"
echo "Submitted dependent fifteen-epoch summary: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${ARCH_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
