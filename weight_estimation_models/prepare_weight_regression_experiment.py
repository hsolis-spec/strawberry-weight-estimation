#!/usr/bin/env python3
"""Audit and freeze the weight-regression experiment data pools."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "reports" / "weight_regression_experiment_nov30" / "data_audit"
GOODFARMS_GT = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/recorded_weight_volume_matches"
    / "physical_berry_measurements.csv"
)
BLUE_HOUSE_GT = (
    PROJECT_ROOT
    / "label_studio_data/weight_dev_manual_tracks_nov8/identity_audit_nov9"
    / "track_weight_quality_label_sheet_user_labeled_main.csv"
)
PSEUDO_COMBINED = (
    PROJECT_ROOT
    / "reports/combined_weight_pseudo_labeled_corpus_nov30"
    / "combined_pseudo_labeled_weights.csv"
)
GOODFARMS_PSEUDO = (
    PROJECT_ROOT
    / "reports/goodfarms_pseudo_label_corpus_nov24/final_vggt_pseudolabels/labels"
    / "training_ready_track_pseudo_labels.csv"
)

SPLIT_SEED = 20261201
PSEUDO_ORDER_SEED = 20261201
SPLIT_COUNTS = {
    "goodfarms": {"experiment_pool": 9, "final_test": 2},
    "blue_house": {"experiment_pool": 41, "final_test": 11},
}
PSEUDO_REGIME_COUNTS = [0, 50, 100, 200, 300, 379, 429]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def numeric_track_ids(value: object) -> set[int]:
    if pd.isna(value):
        return set()
    return {int(token) for token in re.findall(r"\d+", str(value))}


def joined_unique(values: pd.Series) -> str:
    cleaned = sorted({str(value) for value in values if pd.notna(value)})
    return ";".join(cleaned)


def build_ground_truth_manifest() -> pd.DataFrame:
    goodfarms = pd.read_csv(GOODFARMS_GT)
    goodfarms_manifest = pd.DataFrame(
        {
            "sample_id": goodfarms["physical_berry_id"],
            "source_bucket": "goodfarms",
            "source_physical_berry_id": goodfarms["physical_berry_id"],
            "recorded_weight_g": goodfarms["recorded_weight_g"],
            "video_ids": goodfarms["video_id"],
            "track_ids": goodfarms["track_ids"],
            "track_labels": goodfarms["track_ids"],
            "track_fragment_count": goodfarms["track_fragment_count"],
            "track_observation_count": goodfarms["track_fragment_count"],
            "source_csv": str(GOODFARMS_GT.relative_to(PROJECT_ROOT)),
        }
    )

    blue_house = pd.read_csv(BLUE_HOUSE_GT)
    blue_house = blue_house[
        blue_house["physical_berry_id"].notna() & blue_house["recorded_weight_g"].notna()
    ].copy()
    weight_conflicts = blue_house.groupby("physical_berry_id")["recorded_weight_g"].nunique()
    if (weight_conflicts > 1).any():
        raise ValueError("Blue House physical berry IDs have conflicting recorded weights")

    blue_house_rows: list[dict[str, object]] = []
    for physical_id, group in blue_house.groupby("physical_berry_id", sort=True):
        physical_id_int = int(physical_id)
        track_refs = [
            f"{row.video_id}:{row.track_label}"
            for row in group[["video_id", "track_label"]].itertuples(index=False)
        ]
        blue_house_rows.append(
            {
                "sample_id": f"BLUE_HOUSE_BERRY_{physical_id_int:03d}",
                "source_bucket": "blue_house",
                "source_physical_berry_id": str(physical_id_int),
                "recorded_weight_g": float(group["recorded_weight_g"].iloc[0]),
                "video_ids": joined_unique(group["video_id"]),
                "track_ids": joined_unique(group["track_id"]),
                "track_labels": ";".join(track_refs),
                "track_fragment_count": int(len(group)),
                "track_observation_count": int(group["unique_frame_count"].fillna(0).sum()),
                "source_csv": str(BLUE_HOUSE_GT.relative_to(PROJECT_ROOT)),
            }
        )
    blue_house_manifest = pd.DataFrame(blue_house_rows)

    manifest = pd.concat([goodfarms_manifest, blue_house_manifest], ignore_index=True)
    if len(manifest) != 63 or manifest["sample_id"].nunique() != 63:
        raise ValueError(f"Expected 63 unique ground-truth berries, found {len(manifest)}")
    return manifest.sort_values(["source_bucket", "sample_id"]).reset_index(drop=True)


def assign_frozen_splits(manifest: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SPLIT_SEED)
    assigned: list[pd.DataFrame] = []
    for source, counts in SPLIT_COUNTS.items():
        group = manifest[manifest["source_bucket"] == source].copy()
        expected = sum(counts.values())
        if len(group) != expected:
            raise ValueError(f"Expected {expected} {source} berries, found {len(group)}")
        order = rng.permutation(len(group))
        group = group.iloc[order].reset_index(drop=True)
        split_names = [split for split in ("experiment_pool", "final_test") for _ in range(counts[split])]
        group["frozen_split"] = split_names
        group["split_seed"] = SPLIT_SEED
        assigned.append(group)
    result = pd.concat(assigned, ignore_index=True)
    return result.sort_values(["frozen_split", "source_bucket", "sample_id"]).reset_index(drop=True)


def assign_nested_pseudo_order(pseudo: pd.DataFrame) -> pd.DataFrame:
    """Create one source-balanced random order used by every nested regime."""
    rng = np.random.default_rng(PSEUDO_ORDER_SEED)
    source_rows: dict[str, list[int]] = {}
    source_totals = pseudo.groupby("source_bucket").size().to_dict()
    for source, group in pseudo.groupby("source_bucket", sort=True):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        source_rows[source] = indices.tolist()

    selected_counts = {source: 0 for source in source_rows}
    ordered_indices: list[int] = []
    total = len(pseudo)
    for position in range(1, total + 1):
        available = [source for source, rows in source_rows.items() if rows]
        source = max(
            available,
            key=lambda name: (
                position * source_totals[name] / total - selected_counts[name],
                name,
            ),
        )
        ordered_indices.append(source_rows[source].pop())
        selected_counts[source] += 1

    ordered = pseudo.loc[ordered_indices].copy().reset_index(drop=True)
    ordered["nested_pseudo_order"] = np.arange(1, len(ordered) + 1)
    ordered["pseudo_order_seed"] = PSEUDO_ORDER_SEED
    for count in PSEUDO_REGIME_COUNTS[1:]:
        ordered[f"included_in_pseudo_{count:03d}"] = ordered["nested_pseudo_order"] <= count
    return ordered


def audit_pseudo_overlap(
    ground_truth: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pseudo = pd.read_csv(PSEUDO_COMBINED)
    goodfarms_detail = pd.read_csv(GOODFARMS_PSEUDO)
    detail_columns = [
        "physical_berry_id",
        "video_id",
        "source_track_ids",
        "source_track_labels",
        "track_fragment_count",
        "observation_count",
        "unique_frame_count",
        "short_track",
        "duplicated_view_count",
        "pseudo_label_reliability",
        "qa_flagged",
    ]
    detail = goodfarms_detail[detail_columns].rename(
        columns={"physical_berry_id": "sample_id", "source_track_ids": "pseudo_source_track_ids"}
    )
    pseudo = pseudo.merge(detail, on=["sample_id", "video_id"], how="left")
    pseudo["overlaps_ground_truth"] = False
    pseudo["matched_ground_truth_sample_id"] = ""
    pseudo["overlap_track_ids"] = ""

    goodfarms_gt = ground_truth[ground_truth["source_bucket"] == "goodfarms"]
    overlap_rows: list[dict[str, object]] = []
    for pseudo_index, pseudo_row in pseudo[pseudo["source_bucket"] == "goodfarms"].iterrows():
        pseudo_tracks = numeric_track_ids(pseudo_row["pseudo_source_track_ids"])
        for gt_row in goodfarms_gt.itertuples(index=False):
            if str(pseudo_row["video_id"]) != str(gt_row.video_ids):
                continue
            shared = pseudo_tracks & numeric_track_ids(gt_row.track_ids)
            if not shared:
                continue
            shared_text = ";".join(str(value) for value in sorted(shared))
            pseudo.at[pseudo_index, "overlaps_ground_truth"] = True
            pseudo.at[pseudo_index, "matched_ground_truth_sample_id"] = gt_row.sample_id
            pseudo.at[pseudo_index, "overlap_track_ids"] = shared_text
            overlap_rows.append(
                {
                    "pseudo_sample_id": pseudo_row["sample_id"],
                    "pseudo_video_id": pseudo_row["video_id"],
                    "pseudo_track_ids": pseudo_row["pseudo_source_track_ids"],
                    "pseudo_weight_g": pseudo_row["predicted_weight_g"],
                    "ground_truth_sample_id": gt_row.sample_id,
                    "ground_truth_track_ids": gt_row.track_ids,
                    "recorded_weight_g": gt_row.recorded_weight_g,
                    "overlap_track_ids": shared_text,
                }
            )

    overlaps = pd.DataFrame(overlap_rows)
    safe = pseudo[~pseudo["overlaps_ground_truth"]].copy()
    if len(pseudo) != 440 or len(overlaps) != 11 or len(safe) != 429:
        raise ValueError(
            f"Expected 440 full, 11 overlaps, and 429 safe pseudo labels; found "
            f"{len(pseudo)}, {len(overlaps)}, and {len(safe)}"
        )
    return pseudo, overlaps, safe


def write_outputs(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ground_truth = build_ground_truth_manifest()
    ground_truth = assign_frozen_splits(ground_truth)
    pseudo_full, overlaps, pseudo_safe = audit_pseudo_overlap(ground_truth)
    pseudo_safe = assign_nested_pseudo_order(pseudo_safe)

    ground_truth.to_csv(output_dir / "ground_truth_63_frozen_splits.csv", index=False)
    pseudo_full.to_csv(output_dir / "pseudo_labels_440_with_overlap_audit.csv", index=False)
    overlaps.to_csv(output_dir / "pseudo_ground_truth_overlaps_11.csv", index=False)
    pseudo_safe.to_csv(output_dir / "pseudo_labels_leakage_safe_429.csv", index=False)

    split_summary = (
        ground_truth.groupby(["frozen_split", "source_bucket"], as_index=False)
        .agg(
            berry_count=("sample_id", "size"),
            mean_weight_g=("recorded_weight_g", "mean"),
            min_weight_g=("recorded_weight_g", "min"),
            max_weight_g=("recorded_weight_g", "max"),
        )
    )
    split_summary.to_csv(output_dir / "ground_truth_split_summary.csv", index=False)

    pseudo_summary = (
        pseudo_safe.groupby("source_bucket", as_index=False)
        .agg(
            berry_count=("sample_id", "size"),
            mean_weight_g=("predicted_weight_g", "mean"),
            min_weight_g=("predicted_weight_g", "min"),
            max_weight_g=("predicted_weight_g", "max"),
        )
    )
    pseudo_summary.to_csv(output_dir / "pseudo_pool_summary.csv", index=False)

    regime_rows = []
    for index, pseudo_count in enumerate(PSEUDO_REGIME_COUNTS):
        ground_truth_count = 0 if index == len(PSEUDO_REGIME_COUNTS) - 1 else 50
        ground_truth_train = int(round(ground_truth_count * 0.8))
        pseudo_train = int(np.floor(pseudo_count * 0.8))
        regime_rows.append(
            {
                "regime_index": index,
                "ground_truth_count": ground_truth_count,
                "pseudo_count": pseudo_count,
                "total_count": ground_truth_count + pseudo_count,
                "internal_train_ground_truth": ground_truth_train,
                "internal_validation_ground_truth": ground_truth_count - ground_truth_train,
                "internal_train_pseudo": pseudo_train,
                "internal_validation_pseudo": pseudo_count - pseudo_train,
                "internal_train_total": ground_truth_train + pseudo_train,
                "internal_validation_total": (ground_truth_count - ground_truth_train)
                + (pseudo_count - pseudo_train),
            }
        )
    pd.DataFrame(regime_rows).to_csv(output_dir / "experiment_regime_summary.csv", index=False)

    summary = {
        "ground_truth": {
            "total_physical_berries": 63,
            "goodfarms": 11,
            "blue_house": 52,
            "experiment_pool": 50,
            "final_dev": 0,
            "final_test": 13,
            "split_seed": SPLIT_SEED,
        },
        "pseudo_labels": {
            "original_total": 440,
            "overlapping_ground_truth_removed": 11,
            "leakage_safe_total": 429,
            "leakage_safe_by_source": {
                row.source_bucket: int(row.berry_count) for row in pseudo_summary.itertuples(index=False)
            },
            "extreme_values_retained": True,
        },
        "architectures": ["convnext_tiny_track_regressor", "dinov2_vits14_track_regressor"],
        "pseudo_counts_per_regime": PSEUDO_REGIME_COUNTS,
        "ground_truth_counts_per_regime": [50, 50, 50, 50, 50, 50, 0],
        "pseudo_sampling": {
            "nested": True,
            "source_balanced": True,
            "order_seed": PSEUDO_ORDER_SEED,
        },
        "loss": {"name": "mae"},
        "optimizer": {
            "name": "adamw",
            "initial_learning_rate": 0.0003,
            "scheduler": None,
            "adjustment_policy": "manual only if internal validation performance plateaus",
        },
        "internal_validation": {
            "fraction": 0.2,
            "rule": "independent per regime; stratify by label type and source where feasible",
            "architecture_comparison": "share each regime split across both architectures",
        },
    }
    (output_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"Wrote audit artifacts to {output_dir}")


def main() -> None:
    args = parse_args()
    write_outputs(args.output_dir.resolve())


if __name__ == "__main__":
    main()
