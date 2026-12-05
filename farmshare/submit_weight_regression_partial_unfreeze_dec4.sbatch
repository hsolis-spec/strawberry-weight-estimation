#!/usr/bin/env bash
#SBATCH --job-name=gflt_weight_unfreeze
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-4%2
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
mkdir -p logs runs/weight_regression_partial_unfreeze_gt_only_dec4
PYTHON="${PROJECT_ROOT}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }

export TORCH_HOME="${PROJECT_ROOT}/.cache/weight_regression_torch"
export HF_HOME="${PROJECT_ROOT}/.cache/weight_regression_huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Partial-unfreezing run index: ${SLURM_ARRAY_TASK_ID}"
nvidia-smi
"${PYTHON}" - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is unavailable inside the GPU job"
major, _ = torch.cuda.get_device_capability()
assert major >= 8, "This job requires a GPU with bfloat16 support"
print("torch", torch.__version__, "GPU", torch.cuda.get_device_name(0))
PY

"${PYTHON}" weight_estimation_models/train_weight_track_regression_partial_unfreeze.py \
  --run-index "${SLURM_ARRAY_TASK_ID}" \
  --epochs 10 \
  --max-train-views 16 \
  --convnext-chunk-size 16 \
  --dino-chunk-size 4 \
  --weight-decay 0.0001 \
  --gradient-clip-norm 1.0 \
  --device cuda

echo "Completed partial-unfreezing run index: ${SLURM_ARRAY_TASK_ID}"
