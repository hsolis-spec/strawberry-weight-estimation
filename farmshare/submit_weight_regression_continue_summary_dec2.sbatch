#!/usr/bin/env bash
#SBATCH --job-name=gflt_weight_10sum
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR}"
PYTHON="${SLURM_SUBMIT_DIR}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }

"${PYTHON}" weight_estimation_models/summarize_weight_regression_screen.py \
  --model-root runs/weight_regression_14x10_dec2/models \
  --output-root runs/weight_regression_14x10_dec2/summary \
  --expected-runs 14 \
  --title "Ten-Epoch Weight Regression Screen" \
  --selection-note "Best epoch selected independently from epochs 1-10 by internal-validation MAE."
