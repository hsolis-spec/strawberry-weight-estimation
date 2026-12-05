#!/usr/bin/env bash
#SBATCH --job-name=gflt_weight_14x3
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

set -euo pipefail

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
mkdir -p logs runs/weight_regression_14x3_dec1
PYTHON="${PROJECT_ROOT}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }

export TORCH_HOME="${PROJECT_ROOT}/.cache/weight_regression_torch"
export HF_HOME="${PROJECT_ROOT}/.cache/weight_regression_huggingface"
export MPLCONFIGDIR="${PROJECT_ROOT}/.matplotlib-cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

ARCHITECTURES=(convnext_tiny dinov2_vits14)
ARCHITECTURE="${ARCHITECTURES[${SLURM_ARRAY_TASK_ID}]}"
if [[ "${ARCHITECTURE}" == "convnext_tiny" ]]; then
  FRAME_BATCH_SIZE=32
  ENCODER_CHUNK_SIZE=96
else
  FRAME_BATCH_SIZE=8
  ENCODER_CHUNK_SIZE=24
fi

echo "Architecture: ${ARCHITECTURE}"
echo "Feature variants: original, horizontal_flip, random_rotation[-5,+5]"
echo "Seven regimes; three epochs each"
nvidia-smi
"${PYTHON}" - <<'PY'
import torch, torchvision, timm
assert torch.cuda.is_available(), "CUDA is not available inside the GPU job"
print("torch", torch.__version__, "torchvision", torchvision.__version__, "timm", timm.__version__)
print("GPU", torch.cuda.get_device_name(0))
PY

"${PYTHON}" weight_estimation_models/cache_weight_regression_features.py \
  --architecture "${ARCHITECTURE}" \
  --frame-batch-size "${FRAME_BATCH_SIZE}" \
  --encoder-chunk-size "${ENCODER_CHUNK_SIZE}" \
  --num-workers 8 \
  --device cuda

"${PYTHON}" weight_estimation_models/train_weight_track_regression_cached.py \
  --architecture "${ARCHITECTURE}" \
  --epochs 3 \
  --batch-size 8 \
  --learning-rate 0.0003 \
  --weight-decay 0.0001 \
  --dropout 0.3 \
  --gradient-clip-norm 1.0 \
  --attention-hidden-dim 128 \
  --head-hidden-dim 256 \
  --device cuda

echo "Completed architecture: ${ARCHITECTURE}"
