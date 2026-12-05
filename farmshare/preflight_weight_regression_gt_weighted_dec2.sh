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
DATASET_ROOT="reports/weight_regression_experiment_nov30/prepared_datasets"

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

required=(
  "${DATASET_ROOT}/canonical_observations.csv"
  "${CACHE_ROOT}/convnext_tiny.pt"
  "${CACHE_ROOT}/dinov2_vits14.pt"
  "weight_estimation_models/weight_track_regression.py"
  "weight_estimation_models/train_weight_track_regression_cached.py"
  "weight_estimation_models/train_weight_track_regression_gt_weighted.py"
  "weight_estimation_models/summarize_weight_regression_gt_weighted.py"
)
for index in 02 03 04 05; do
  required+=("${DATASET_ROOT}/regimes/regime_${index}_"*/samples.csv)
done
for path in "${required[@]}"; do
  [[ -s "${path}" ]] || { echo "PRECHECK FAILED: missing or empty ${path}" >&2; exit 1; }
done

"${PYTHON}" - <<PY
import pandas as pd
import torch
from pathlib import Path

dataset_root = Path("${DATASET_ROOT}")
cache_root = Path("${CACHE_ROOT}")
expected = {
    2: {"weight": 2, "train": {"ground_truth": 40, "pseudo": 80}, "validation": {"ground_truth": 10, "pseudo": 20}},
    3: {"weight": 4, "train": {"ground_truth": 40, "pseudo": 160}, "validation": {"ground_truth": 10, "pseudo": 40}},
    4: {"weight": 6, "train": {"ground_truth": 40, "pseudo": 240}, "validation": {"ground_truth": 10, "pseudo": 60}},
    5: {"weight": 8, "train": {"ground_truth": 40, "pseudo": 303}, "validation": {"ground_truth": 10, "pseudo": 76}},
}
for regime_index, spec in expected.items():
    folder = next((dataset_root / "regimes").glob(f"regime_{regime_index:02d}_*"))
    samples = pd.read_csv(folder / "samples.csv")
    for split_name, expected_counts in (("internal_train", spec["train"]), ("internal_validation", spec["validation"])):
        observed = samples[samples.regime_split == split_name].label_source.value_counts().to_dict()
        assert observed == expected_counts, (folder, split_name, observed, expected_counts)
        weighted_gt = spec["weight"] * observed["ground_truth"]
        share = weighted_gt / (weighted_gt + observed["pseudo"])
        assert share >= 0.5, (folder, split_name, share)
        print(folder.name, split_name, observed, f"weighted_GT_share={share:.4f}")

observation_count = len(pd.read_csv(dataset_root / "canonical_observations.csv"))
assert observation_count == 24816
for architecture in ("convnext_tiny", "dinov2_vits14"):
    payload = torch.load(cache_root / f"{architecture}.pt", map_location="cpu", weights_only=False)
    assert payload["architecture"] == architecture
    assert len(payload["observation_ids"]) == observation_count
    assert payload["features"].shape[:2] == (observation_count, 3)
    assert payload["geometry"].shape == (observation_count, 4)
    print(architecture, tuple(payload["features"].shape), "cache OK")
PY

"${PYTHON}" -m py_compile \
  weight_estimation_models/train_weight_track_regression_gt_weighted.py \
  weight_estimation_models/summarize_weight_regression_gt_weighted.py

echo "PRECHECK PASSED: 8 fresh composition-weighted runs are ready."
echo "Feature cache: ${CACHE_ROOT}"
