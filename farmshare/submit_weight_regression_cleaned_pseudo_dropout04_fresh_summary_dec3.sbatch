#!/usr/bin/env bash
#SBATCH --job-name=gflt_clean_do04s
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON="${SLURM_SUBMIT_DIR}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }
"${PYTHON}" weight_estimation_models/summarize_weight_regression_cleaned_pseudo.py \
  --model-root runs/weight_regression_cleaned_pseudo_dropout04_fresh_12x10_dec3/models \
  --output-root runs/weight_regression_cleaned_pseudo_dropout04_fresh_12x10_dec3/summary \
  --expected-runs 12 \
  --description "Fresh epochs 1-10 with dropout 0.4 after removing pseudo labels above 65 g."
