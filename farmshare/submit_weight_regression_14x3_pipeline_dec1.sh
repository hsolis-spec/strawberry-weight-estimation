#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

ARCH_JOB="$(sbatch --parsable farmshare/submit_weight_regression_14x3_screen_dec1.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${ARCH_JOB}" farmshare/submit_weight_regression_14x3_summary_dec1.sbatch)"
cat > farmshare/last_weight_regression_14x3_jobs.txt <<EOF
architecture_array=${ARCH_JOB}
summary=${SUMMARY_JOB}
EOF

echo "Submitted 14-run architecture array: ${ARCH_JOB}"
echo "Submitted dependent summary job: ${SUMMARY_JOB}"
echo "Status:"
echo "sacct -X -j ${ARCH_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
