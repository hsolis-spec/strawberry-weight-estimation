#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs
TRAIN_JOB="$(sbatch --parsable farmshare/submit_weight_regression_cleaned_pseudo_dropout05_continue_dec3.sbatch)"
SUMMARY_JOB="$(sbatch --parsable --dependency="afterok:${TRAIN_JOB}" farmshare/submit_weight_regression_cleaned_pseudo_dropout05_continue_summary_dec3.sbatch)"
printf 'training_array=%s\nsummary=%s\n' "${TRAIN_JOB}" "${SUMMARY_JOB}" \
  > farmshare/last_weight_regression_cleaned_pseudo_dropout05_continue_jobs.txt
echo "Submitted epochs 11-20 dropout-0.5 array: ${TRAIN_JOB}"
echo "Submitted dependent summary: ${SUMMARY_JOB}"
echo "sacct -X -j ${TRAIN_JOB},${SUMMARY_JOB} --format=JobID,JobName%24,State,Elapsed,ExitCode"
