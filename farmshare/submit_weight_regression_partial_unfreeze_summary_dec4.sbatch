#!/usr/bin/env bash
#SBATCH --job-name=gflt_weight_unfr_sum
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
PYTHON="${PROJECT_ROOT}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }

"${PYTHON}" weight_estimation_models/summarize_weight_regression_partial_unfreeze.py \
  --run-root runs/weight_regression_partial_unfreeze_gt_only_dec4
