#!/usr/bin/env bash
#SBATCH --job-name=gflt_weight_lr1e4
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
mkdir -p logs runs/weight_regression_14x25_dropout04_lr1e4_dec2
PYTHON="${PROJECT_ROOT}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }

export MPLCONFIGDIR="${PROJECT_ROOT}/.matplotlib-cache"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

ARCHITECTURES=(convnext_tiny dinov2_vits14)
ARCHITECTURE="${ARCHITECTURES[${SLURM_ARRAY_TASK_ID}]}"

echo "Architecture: ${ARCHITECTURE}"
echo "Source branch: dropout 0.4 through epoch 15"
echo "Continuation: epoch 15 -> epochs 16-25"
echo "Learning rate: 0.0001 (decreased from 0.0003)"
echo "Weight decay: 0.0001 (unchanged)"
echo "Dropout: 0.4 (unchanged)"
"${PYTHON}" - <<'PY'
import torch
print("torch", torch.__version__)
print("CPU threads", torch.get_num_threads())
PY

"${PYTHON}" weight_estimation_models/continue_weight_track_regression_cached.py \
  --architecture "${ARCHITECTURE}" \
  --dataset-root reports/weight_regression_experiment_nov30/prepared_datasets \
  --cache-root runs/weight_regression_14x3_dec1/feature_cache \
  --source-model-root runs/weight_regression_14x15_dropout04_dec2/models \
  --output-root runs/weight_regression_14x25_dropout04_lr1e4_dec2/models \
  --source-epoch 15 \
  --end-epoch 25 \
  --batch-size 8 \
  --learning-rate 0.0001 \
  --weight-decay 0.0001 \
  --dropout 0.4 \
  --gradient-clip-norm 1.0 \
  --attention-hidden-dim 128 \
  --head-hidden-dim 256 \
  --device cpu

echo "Completed architecture through epoch 25: ${ARCHITECTURE}"
