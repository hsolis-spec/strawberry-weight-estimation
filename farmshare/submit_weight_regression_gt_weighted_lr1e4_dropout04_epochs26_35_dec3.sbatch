#!/usr/bin/env bash
#SBATCH --job-name=gflt_gtw_lrdo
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
mkdir -p logs
PYTHON="${PROJECT_ROOT}/.venv_weight_regression/bin/python"
[[ -x "${PYTHON}" ]] || { echo "Missing project Python: ${PYTHON}" >&2; exit 1; }

if [[ -s runs/weight_regression_14x3_dec1/feature_cache/convnext_tiny.pt && \
      -s runs/weight_regression_14x3_dec1/feature_cache/dinov2_vits14.pt ]]; then
  CACHE_ROOT="runs/weight_regression_14x3_dec1/feature_cache"
else
  CACHE_ROOT="farmshare_results/weight_regression_14x3_completed_20261202/feature_cache"
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
ARCHITECTURES=(convnext_tiny dinov2_vits14)
ARCHITECTURE="${ARCHITECTURES[${SLURM_ARRAY_TASK_ID}]}"

echo "Trial B architecture: ${ARCHITECTURE}"
echo "Fork: exact epoch-25 LR-1e-4 checkpoint -> epochs 26-35"
echo "Epochs 26-35: learning_rate=1e-4, dropout=0.4, weight_decay=1e-4"
echo "Restoring model, AdamW, data-generator, Torch, and CUDA RNG state"

"${PYTHON}" weight_estimation_models/train_weight_track_regression_gt_weighted.py \
  --architecture "${ARCHITECTURE}" \
  --dataset-root reports/weight_regression_experiment_nov30/prepared_datasets \
  --cache-root "${CACHE_ROOT}" \
  --source-model-root runs/weight_regression_gt_weighted_r3_r6_lr1e4_epochs21_25_dec3/models \
  --source-epoch 25 \
  --output-root runs/weight_regression_gt_weighted_r3_r6_lr1e4_dropout04_epochs26_35_dec3/models \
  --regime-indexes 2,3,4,5 \
  --epochs 35 \
  --batch-size 8 \
  --learning-rate 0.0001 \
  --weight-decay 0.0001 \
  --dropout 0.4 \
  --gradient-clip-norm 1.0 \
  --attention-hidden-dim 128 \
  --head-hidden-dim 256 \
  --device cpu

echo "Completed Trial B through epoch 35: ${ARCHITECTURE}"

