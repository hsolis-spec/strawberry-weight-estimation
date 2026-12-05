#!/usr/bin/env python3
"""Build six nested weight-regression regimes after removing pseudo labels above 65 g."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ROOT = (
    PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_dec3_cleaned_pseudo/prepared_datasets"
)
REGIME_SEED_BASE = 20261230
MAX_PSEUDO_WEIGHT_G = 65.0
REGIMES = (
    (0, 50, 0, 1.0),
    (1, 50, 50, 1.0),
    (2, 50, 100, 2.0),
    (3, 50, 200, 4.0),
    (4, 50, 309, 6.0),
    (5, 0, 359, 1.0),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def stratified_internal_split(samples: pd.DataFrame, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    desired_validation = int(round(len(samples) * 0.2))
    groups = list(samples.groupby(["label_source", "source_bucket"], sort=True))
    quotas: dict[tuple[str, str], int] = {}
    fractions: list[tuple[float, tuple[str, str]]] = []
    for key, group in groups:
        exact = len(group) * 0.2
        base = int(math.floor(exact))
        quotas[key] = base
        fractions.append((exact - base, key))
    remaining = desired_validation - sum(quotas.values())
    for _, key in sorted(
        fractions, key=lambda item: (item[0], item[1]), reverse=True
    )[:remaining]:
        quotas[key] += 1

    assignments = pd.Series("internal_train", index=samples.index, dtype=object)
    for key, group in groups:
        indexes = group.index.to_numpy(copy=True)
        rng.shuffle(indexes)
        assignments.loc[indexes[: quotas[key]]] = "internal_validation"
    if int((assignments == "internal_validation").sum()) != desired_validation:
        raise ValueError("Internal validation count mismatch")
    return assignments


def weighted_gt_share(samples: pd.DataFrame, gt_weight: float) -> float:
    counts = samples["label_source"].value_counts().to_dict()
    gt_count = int(counts.get("ground_truth", 0))
    pseudo_count = int(counts.get("pseudo", 0))
    denominator = gt_weight * gt_count + pseudo_count
    if denominator <= 0:
        raise ValueError("Cannot calculate weighted share for an empty split")
    return gt_weight * gt_count / denominator


def main() -> None:
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite prepared data: {output_root}")
    output_root.mkdir(parents=True)

    samples = pd.read_csv(source_root / "canonical_samples.csv")
    ground_truth = samples[samples["label_source"] == "ground_truth"].copy()
    pseudo = samples[samples["label_source"] == "pseudo"].copy()
    if len(ground_truth) != 63 or len(pseudo) != 429:
        raise ValueError(
            f"Expected 63 ground-truth and 429 pseudo berries; found "
            f"{len(ground_truth)} and {len(pseudo)}"
        )

    removed = pseudo[pseudo["target_weight_g"] > MAX_PSEUDO_WEIGHT_G].copy()
    cleaned = pseudo[pseudo["target_weight_g"] <= MAX_PSEUDO_WEIGHT_G].copy()
    if len(removed) != 70 or len(cleaned) != 359:
        raise ValueError(
            f"Expected 70 removed and 359 retained pseudo labels; found "
            f"{len(removed)} and {len(cleaned)}"
        )
    cleaned = cleaned.sort_values("nested_pseudo_order").reset_index(drop=True)
    cleaned["original_nested_pseudo_order"] = cleaned["nested_pseudo_order"].astype(int)
    cleaned["nested_pseudo_order"] = np.arange(1, len(cleaned) + 1)

    canonical_samples = pd.concat([ground_truth, cleaned], ignore_index=True)
    canonical_samples.to_csv(output_root / "canonical_samples.csv", index=False)
    removed.to_csv(output_root / "pseudo_labels_removed_above_65g.csv", index=False)
    shutil.copy2(
        source_root / "canonical_observations.csv",
        output_root / "canonical_observations.csv",
    )
    shutil.copytree(source_root / "final_test_locked", output_root / "final_test_locked")

    experiment_gt = ground_truth[ground_truth["frozen_split"] == "experiment_pool"].copy()
    if len(experiment_gt) != 50:
        raise ValueError(f"Expected 50 experiment-pool GT berries, found {len(experiment_gt)}")

    regime_rows: list[dict[str, object]] = []
    regime_root = output_root / "regimes"
    regime_root.mkdir()
    for regime_index, gt_count, pseudo_count, gt_weight in REGIMES:
        selected_gt = experiment_gt if gt_count else experiment_gt.iloc[0:0]
        selected_pseudo = cleaned[cleaned["nested_pseudo_order"] <= pseudo_count]
        selected = pd.concat([selected_gt, selected_pseudo], ignore_index=True)
        selected["regime_split"] = stratified_internal_split(
            selected, REGIME_SEED_BASE + regime_index
        ).to_numpy()
        folder = regime_root / (
            f"regime_{regime_index:02d}_gt{gt_count:03d}_pseudo{pseudo_count:03d}"
        )
        folder.mkdir()
        selected.to_csv(folder / "samples.csv", index=False)

        train = selected[selected["regime_split"] == "internal_train"]
        validation = selected[selected["regime_split"] == "internal_validation"]
        row = {
            "regime_index": regime_index,
            "regime": folder.name,
            "ground_truth_count": gt_count,
            "pseudo_count": pseudo_count,
            "total_count": len(selected),
            "gt_coefficient": gt_weight,
            "internal_train_count": len(train),
            "internal_validation_count": len(validation),
            "internal_train_gt": int((train["label_source"] == "ground_truth").sum()),
            "internal_train_pseudo": int((train["label_source"] == "pseudo").sum()),
            "internal_validation_gt": int(
                (validation["label_source"] == "ground_truth").sum()
            ),
            "internal_validation_pseudo": int(
                (validation["label_source"] == "pseudo").sum()
            ),
            "weighted_gt_share_train": weighted_gt_share(train, gt_weight),
            "weighted_gt_share_validation": weighted_gt_share(validation, gt_weight),
            "split_seed": REGIME_SEED_BASE + regime_index,
        }
        regime_rows.append(row)
        (folder / "summary.json").write_text(json.dumps(row, indent=2) + "\n")

    regime_frame = pd.DataFrame(regime_rows)
    regime_frame.to_csv(output_root / "cleaned_regime_matrix.csv", index=False)
    summary = {
        "source_pseudo_count": 429,
        "pseudo_weight_threshold_g": MAX_PSEUDO_WEIGHT_G,
        "threshold_rule": "retain target_weight_g <= 65; remove target_weight_g > 65",
        "removed_pseudo_count": len(removed),
        "retained_pseudo_count": len(cleaned),
        "ground_truth_count": len(ground_truth),
        "regime_count": len(REGIMES),
        "architecture_count": 2,
        "experiment_count": 2 * len(REGIMES),
        "regime_seed_base": REGIME_SEED_BASE,
        "nested_cleaned_pseudo_order": True,
        "original_pseudo_order_preserved_after_filtering": True,
    }
    (output_root / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(regime_frame.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
