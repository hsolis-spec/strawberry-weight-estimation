#!/usr/bin/env bash
#SBATCH --job-name=gflt_weight_clean
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-1%2
#SBATCH --output=logs/slurm-%x-%A_%a.out
#SBATCH --error=logs/slurm-%x-%A_%a.err

set -euo pipefail
PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
cd "${PROJECT_ROOT}"
mkdir -p logs runs/weight_regression_cleaned_pseudo_12x10_dec3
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

echo "Architecture: ${ARCHITECTURE}"
echo "Fresh regimes R1-R6; GT coefficients: 1/1/2/4/6/N-A"
echo "Pseudo labels above 65 g removed; retained pseudo pool: 359"
echo "Epochs 1-10: dropout=0.3, lr=3e-4, weight_decay=1e-4"
echo "Device: CPU; frozen feature cache: ${CACHE_ROOT}"

"${PYTHON}" weight_estimation_models/train_weight_track_regression_cleaned_pseudo.py \
  --architecture "${ARCHITECTURE}" \
  --dataset-root reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets \
  --cache-root "${CACHE_ROOT}" \
  --output-root runs/weight_regression_cleaned_pseudo_12x10_dec3/models \
  --regime-indexes 0,1,2,3,4,5 \
  --epochs 10 \
  --batch-size 8 \
  --learning-rate 0.0003 \
  --weight-decay 0.0001 \
  --dropout 0.3 \
  --gradient-clip-norm 1.0 \
  --attention-hidden-dim 128 \
  --head-hidden-dim 256 \
  --device cpu

echo "Completed six regimes for architecture: ${ARCHITECTURE}"
