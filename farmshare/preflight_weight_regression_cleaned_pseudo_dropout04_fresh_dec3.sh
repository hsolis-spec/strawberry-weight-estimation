#!/usr/bin/env bash

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -x "${ROOT}/.venv_weight_regression/bin/python" ]]; then
  PYTHON="${ROOT}/.venv_weight_regression/bin/python"
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
else
  echo "PRECHECK FAILED: no usable isolated Python environment found" >&2
  exit 1
fi

DATASET_ROOT="reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets"
OUTPUT_ROOT="runs/weight_regression_cleaned_pseudo_dropout04_fresh_12x10_dec3"
[[ ! -e "${OUTPUT_ROOT}" ]] || {
  echo "PRECHECK FAILED: refusing to overwrite ${OUTPUT_ROOT}" >&2
  exit 1
}

if [[ -s runs/weight_regression_14x3_dec1/feature_cache/convnext_tiny.pt && \
      -s runs/weight_regression_14x3_dec1/feature_cache/dinov2_vits14.pt ]]; then
  CACHE_ROOT="runs/weight_regression_14x3_dec1/feature_cache"
elif [[ -s farmshare_results/weight_regression_14x3_completed_20261202/feature_cache/convnext_tiny.pt && \
        -s farmshare_results/weight_regression_14x3_completed_20261202/feature_cache/dinov2_vits14.pt ]]; then
  CACHE_ROOT="farmshare_results/weight_regression_14x3_completed_20261202/feature_cache"
else
  echo "PRECHECK FAILED: frozen feature caches were not found" >&2
  exit 1
fi

"${PYTHON}" - <<PY
from pathlib import Path
import pandas as pd
import torch
from weight_estimation_models import train_weight_track_regression_cleaned_pseudo as cleaned

dataset_root = Path("${DATASET_ROOT}")
cache_root = Path("${CACHE_ROOT}")
expected = {
    0: (50, 0, 1.0), 1: (50, 50, 1.0), 2: (50, 100, 2.0),
    3: (50, 200, 4.0), 4: (50, 309, 6.0), 5: (0, 359, 1.0),
}
assert cleaned.trainer.REGIME_GT_WEIGHTS == {key: value[2] for key, value in expected.items()}
samples = pd.read_csv(dataset_root / "canonical_samples.csv")
assert len(samples) == 422
assert (samples.label_source == "ground_truth").sum() == 63
pseudo = samples[samples.label_source == "pseudo"]
assert len(pseudo) == 359 and pseudo.target_weight_g.max() <= 65
for index, (gt_count, pseudo_count, _) in expected.items():
    folder = next((dataset_root / "regimes").glob(f"regime_{index:02d}_*"))
    frame = pd.read_csv(folder / "samples.csv")
    counts = frame.label_source.value_counts().to_dict()
    assert counts.get("ground_truth", 0) == gt_count
    assert counts.get("pseudo", 0) == pseudo_count
    assert set(frame.regime_split) == {"internal_train", "internal_validation"}

observation_count = len(pd.read_csv(dataset_root / "canonical_observations.csv"))
assert observation_count == 24816
for architecture in ("convnext_tiny", "dinov2_vits14"):
    payload = torch.load(cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False)
    assert payload["architecture"] == architecture
    assert len(payload["observation_ids"]) == observation_count
    assert payload["features"].shape[:2] == (observation_count, 3)
    print(architecture, tuple(payload["features"].shape), "cache OK")
print("Fresh dropout-0.4 branch inputs are valid.")
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/train_weight_track_regression_gt_weighted.py \
  weight_estimation_models/train_weight_track_regression_cleaned_pseudo.py \
  weight_estimation_models/summarize_weight_regression_cleaned_pseudo.py

echo "PRECHECK PASSED: fresh dropout-0.4 12-run screen is ready."
echo "Feature cache: ${CACHE_ROOT}"
