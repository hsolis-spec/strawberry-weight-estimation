#!/usr/bin/env python3
"""Normalize Blue House pseudo-labels into a track-level training target table."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = (
    PROJECT_ROOT
    / "reports/blue_house_weight_pseudo_labels_farmshare_nov21/full_v1/merged"
    / "track_estimates_selected_aggregation.csv"
)
DEFAULT_SUCCESS = DEFAULT_SOURCE.parent / "FULL_SUCCESS.json"
DEFAULT_OBSERVATIONS = (
    PROJECT_ROOT
    / "reports/blue_house_weight_pseudo_labels_nov20/selected_track_observations.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "datasets/strawberry_weight_multisource/pseudo_labels/blue_house_nov22"
    / "track_weight_pseudo_labels.csv"
)


FIELDS = (
    "sample_id",
    "group_id",
    "source_bucket",
    "video_id",
    "track_id",
    "track_label",
    "target_weight_g",
    "target_kind",
    "candidate_id",
    "aggregation_method",
    "input_observation_count",
    "first_frame_index",
    "last_frame_index",
    "unit_alpha_volume_cm3",
    "hidden_thickness_ratio_alpha",
    "density_g_per_cm3",
    "estimated_volume_cm3",
    "expected_weight_min_g",
    "expected_weight_max_g",
    "weight_in_expected_range",
    "training_status",
    "exclusion_reason",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def run(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source.resolve()
    observations_path = args.observations.resolve()
    success = json.loads(args.success.resolve().read_text(encoding="utf-8"))
    rows = read_rows(source)
    observations = read_rows(observations_path)
    candidate_id = str(success["candidate_id"])

    observation_counts: dict[tuple[str, int], int] = {}
    for row in observations:
        key = (row["video_id"], int(row["track_id"]))
        observation_counts[key] = observation_counts.get(key, 0) + 1

    output_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    weights: list[float] = []
    for row in rows:
        video_id = row["video_id"]
        track_id = int(row["track_id"])
        key = (video_id, track_id)
        if key in seen:
            raise ValueError(f"Duplicate track-level target: {key}")
        seen.add(key)
        expected_observations = observation_counts.get(key)
        if expected_observations is None:
            raise ValueError(f"Track target has no selected input observations: {key}")
        if expected_observations != int(row["input_observation_count"]):
            raise ValueError(
                f"Input observation mismatch for {key}: "
                f"target={row['input_observation_count']} manifest={expected_observations}"
            )

        weight = float(row["estimated_weight_g"])
        if not math.isfinite(weight):
            raise ValueError(f"Non-finite target weight for {key}: {weight}")
        in_range = args.minimum_weight_g <= weight <= args.maximum_weight_g
        weights.append(weight)
        output_rows.append(
            {
                "sample_id": f"blue_house::{video_id}::{row['track_label']}",
                "group_id": f"{video_id}::{row['track_label']}",
                "source_bucket": "blue_house",
                "video_id": video_id,
                "track_id": track_id,
                "track_label": row["track_label"],
                "target_weight_g": weight,
                "target_kind": "pseudo_label",
                "candidate_id": candidate_id,
                "aggregation_method": row["aggregation_method"],
                "input_observation_count": int(row["input_observation_count"]),
                "first_frame_index": int(row["first_frame_index"]),
                "last_frame_index": int(row["last_frame_index"]),
                "unit_alpha_volume_cm3": float(row["unit_alpha_volume_cm3"]),
                "hidden_thickness_ratio_alpha": float(
                    row["hidden_thickness_ratio_alpha"]
                ),
                "density_g_per_cm3": float(row["density_g_per_cm3"]),
                "estimated_volume_cm3": float(row["estimated_volume_cm3"]),
                "expected_weight_min_g": args.minimum_weight_g,
                "expected_weight_max_g": args.maximum_weight_g,
                "weight_in_expected_range": in_range,
                "training_status": "hold_for_labeler_qc",
                "exclusion_reason": "" if in_range else "outside_expected_0_65_g_range",
            }
        )

    if len(rows) != int(success["track_count"]):
        raise ValueError(
            f"Track count mismatch: labels={len(rows)} success={success['track_count']}"
        )
    extra_observation_tracks = sorted(set(observation_counts) - seen)
    if extra_observation_tracks:
        raise ValueError(
            "Selected input observations have no track target: "
            f"{extra_observation_tracks[:10]}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)

    in_range_count = sum(
        args.minimum_weight_g <= value <= args.maximum_weight_g for value in weights
    )
    summary = {
        "schema_version": "blue_house_track_weight_pseudo_labels_v1",
        "status": "hold_for_labeler_qc",
        "training_ready": False,
        "reason": "Frozen Blue House labeler failed the expected 0-65 g range check.",
        "source": str(source),
        "input_observation_manifest": str(observations_path),
        "join_keys": ["video_id", "track_id"],
        "split_group_key": "group_id",
        "output": str(args.output.resolve()),
        "candidate_id": candidate_id,
        "track_count": len(output_rows),
        "unique_track_count": len(seen),
        "finite_weight_count": sum(math.isfinite(value) for value in weights),
        "minimum_weight_g": min(weights),
        "maximum_weight_g": max(weights),
        "expected_range_g": [args.minimum_weight_g, args.maximum_weight_g],
        "within_expected_range_count": in_range_count,
        "outside_expected_range_count": len(weights) - in_range_count,
        "below_expected_range_count": sum(
            value < args.minimum_weight_g for value in weights
        ),
        "above_expected_range_count": sum(
            value > args.maximum_weight_g for value in weights
        ),
    }
    summary_path = args.output.with_name("track_weight_pseudo_labels_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--success", type=Path, default=DEFAULT_SUCCESS)
    parser.add_argument("--observations", type=Path, default=DEFAULT_OBSERVATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--minimum-weight-g", type=float, default=0.0)
    parser.add_argument("--maximum-weight-g", type=float, default=65.0)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
