#!/usr/bin/env python3
"""Finalize full-corpus GoodFarms VGGT affine pseudo-labels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from typing import Any


VGGT_IDS = (
    "cat3_vggt_voxel096_affine__density02",
    "cat3_vggt_voxel128_affine__density04",
    "cat3_vggt_voxel160_affine__density04",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def berry_number(berry_id: str) -> int:
    return int(berry_id.removeprefix("GF"))


def point_count(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        for raw_line in handle:
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                return int(line.split()[-1])
            if line == "end_header":
                break
    return None


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def run(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest_csv).resolve()
    repair_path = Path(args.repair_csv).resolve()
    candidates_path = Path(args.candidates_json).resolve()
    point_cloud_root = Path(args.point_cloud_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = read_csv(manifest_path)
    manifest = {row["physical_berry_id"]: row for row in manifest_rows}
    if len(manifest) != 125:
        raise RuntimeError(f"Expected 125 GoodFarms berries, found {len(manifest)}")

    repair_rows = read_csv(repair_path)
    repairs = {row["physical_berry_id"]: row for row in repair_rows}
    frozen = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidates_by_id = {row["candidate_id"]: row for row in frozen["candidates"]}
    candidates = [candidates_by_id[candidate_id] for candidate_id in VGGT_IDS]

    candidate_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for berry_id in sorted(repairs, key=berry_number):
        repair = repairs[berry_id]
        source = manifest.get(berry_id)
        if source is None:
            raise RuntimeError(f"Repair output has unknown berry {berry_id}")
        weights: dict[str, float] = {}
        for candidate in candidates:
            native_column = candidate["native_volume_column"]
            status_column = native_column.replace("native_volume", "status")
            if repair.get(status_column) != "ok" or not repair.get(native_column):
                raise RuntimeError(
                    f"Missing valid {native_column} for {berry_id}: "
                    f"status={repair.get(status_column)!r}"
                )
            native = float(repair[native_column])
            volume_ml = float(candidate["slope"]) * native + float(
                candidate["intercept_ml"]
            )
            weight_g = volume_ml * float(candidate["density_g_per_ml"])
            weights[candidate["candidate_id"]] = weight_g
            candidate_rows.append(
                {
                    "physical_berry_id": berry_id,
                    "video_id": source["video_id"],
                    "source_track_ids": source["track_ids"],
                    "source_track_labels": source["track_labels"],
                    "candidate_id": candidate["candidate_id"],
                    "model_family": candidate["family"],
                    "native_volume_column": native_column,
                    "native_volume_proxy": native,
                    "affine_slope": candidate["slope"],
                    "affine_intercept_ml": candidate["intercept_ml"],
                    "density_g_per_ml": candidate["density_g_per_ml"],
                    "predicted_volume_ml": volume_ml,
                    "predicted_weight_g": weight_g,
                    "calibration_policy": "frozen_no_goodfarms_refitting",
                }
            )

        values = [weights[candidate_id] for candidate_id in VGGT_IDS]
        average_weight = mean(values)
        cloud_path = point_cloud_root / berry_id / "object_points.ply"
        count = point_count(cloud_path)
        below_zero = average_weight < 0
        above_65 = average_weight > 65
        label_rows.append(
            {
                "source_bucket": "goodfarms",
                "physical_berry_id": berry_id,
                "video_id": source["video_id"],
                "source_track_ids": source["track_ids"],
                "source_track_labels": source["track_labels"],
                "track_fragment_count": source["track_fragment_count"],
                "observation_count": source["observation_count"],
                "unique_frame_count": source["unique_frame_count"],
                "short_track": as_bool(source["short_track"]),
                "duplicated_view_count": source["duplicated_view_count"],
                "pseudo_label_reliability": source["pseudo_label_reliability"],
                "point_count": count,
                "pseudo_weight_g": average_weight,
                "voxel096_affine_weight_g": weights[VGGT_IDS[0]],
                "voxel128_affine_weight_g": weights[VGGT_IDS[1]],
                "voxel160_affine_weight_g": weights[VGGT_IDS[2]],
                "component_weight_min_g": min(values),
                "component_weight_max_g": max(values),
                "component_weight_range_g": max(values) - min(values),
                "pseudo_label_model": "mean_of_frozen_vggt_voxel096_128_160_affine",
                "pseudo_label_status": "complete",
                "weight_below_0_g": below_zero,
                "weight_above_65_g": above_65,
                "qa_flagged": below_zero or above_65 or bool(count is not None and count < 100),
                "point_cloud_path": str(cloud_path.resolve()),
            }
        )

    complete_ids = {row["physical_berry_id"] for row in label_rows}
    crop_failures = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.standard_crop_failures_csv).resolve())
    }
    surface_failures = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.surface_failures_csv).resolve())
    }
    excluded_rows: list[dict[str, Any]] = []
    for berry_id in sorted(set(manifest) - complete_ids, key=berry_number):
        source = manifest[berry_id]
        cloud_path = point_cloud_root / berry_id / "object_points.ply"
        if berry_id in crop_failures:
            stage = "vggt_full_frame_preprocessing"
            reason = crop_failures[berry_id]["reason"]
        elif berry_id in surface_failures:
            stage = "poisson_surface_reconstruction"
            reason = "Open3D failed to close the Poisson surface loop"
        else:
            stage = "unknown"
            reason = "No complete three-resolution voxel reconstruction"
        excluded_rows.append(
            {
                "physical_berry_id": berry_id,
                "video_id": source["video_id"],
                "source_track_ids": source["track_ids"],
                "source_track_labels": source["track_labels"],
                "stage": stage,
                "reason": reason,
                "point_count": point_count(cloud_path),
                "pseudo_label_status": "excluded_no_equivalent_frozen_prediction",
            }
        )

    if len(label_rows) + len(excluded_rows) != len(manifest):
        raise RuntimeError("Complete and excluded rows do not cover the full manifest")

    candidate_fields = list(candidate_rows[0])
    label_fields = list(label_rows[0])
    excluded_fields = list(excluded_rows[0]) if excluded_rows else [
        "physical_berry_id",
        "video_id",
        "source_track_ids",
        "source_track_labels",
        "stage",
        "reason",
        "point_count",
        "pseudo_label_status",
    ]
    write_csv(output_root / "frozen_candidate_predictions.csv", candidate_rows, candidate_fields)
    write_csv(output_root / "complete_numeric_pseudo_labels.csv", label_rows, label_fields)
    write_csv(output_root / "training_ready_track_pseudo_labels.csv", label_rows, label_fields)
    write_csv(
        output_root / "qa_flagged_pseudo_labels.csv",
        [row for row in label_rows if row["qa_flagged"]],
        label_fields,
    )
    write_csv(output_root / "excluded_from_pseudo_labels.csv", excluded_rows, excluded_fields)

    enriched_rows: list[dict[str, Any]] = []
    labels_by_id = {row["physical_berry_id"]: row for row in label_rows}
    excluded_by_id = {row["physical_berry_id"]: row for row in excluded_rows}
    for source in sorted(manifest_rows, key=lambda row: berry_number(row["physical_berry_id"])):
        berry_id = source["physical_berry_id"]
        enriched = dict(source)
        if berry_id in labels_by_id:
            label = labels_by_id[berry_id]
            enriched.update(
                {
                    "label_status": "pseudo_labeled",
                    "pseudo_weight_g": label["pseudo_weight_g"],
                    "voxel096_weight_g": label["voxel096_affine_weight_g"],
                    "voxel128_weight_g": label["voxel128_affine_weight_g"],
                    "voxel160_weight_g": label["voxel160_affine_weight_g"],
                    "pseudo_label_model": label["pseudo_label_model"],
                    "weight_below_0_g": label["weight_below_0_g"],
                    "weight_above_65_g": label["weight_above_65_g"],
                }
            )
        else:
            enriched.update(
                {
                    "label_status": excluded_by_id[berry_id]["pseudo_label_status"],
                    "pseudo_weight_g": "",
                    "voxel096_weight_g": "",
                    "voxel128_weight_g": "",
                    "voxel160_weight_g": "",
                    "pseudo_label_model": "",
                    "weight_below_0_g": "",
                    "weight_above_65_g": "",
                }
            )
        enriched_rows.append(enriched)
    write_csv(
        output_root / "physical_berry_manifest_with_pseudo_labels.csv",
        enriched_rows,
        list(enriched_rows[0]),
    )

    prediction_values = [float(row["pseudo_weight_g"]) for row in label_rows]
    component_policy_counts: dict[str, dict[str, int]] = {}
    for resolution in ("096", "128", "160"):
        column = f"voxel_{resolution}_component_policy"
        counts: dict[str, int] = {}
        for repair in repair_rows:
            policy = repair.get(column, "unrecorded")
            counts[policy] = counts.get(policy, 0) + 1
        component_policy_counts[resolution] = counts
    summary = {
        "status": "complete",
        "source_bucket": "goodfarms",
        "manifest_berry_count": len(manifest),
        "pseudo_labeled_berry_count": len(label_rows),
        "excluded_berry_count": len(excluded_rows),
        "candidate_count": len(candidates),
        "candidate_prediction_count": len(candidate_rows),
        "candidate_refitting_performed": False,
        "aggregation": "arithmetic_mean_of_three_frozen_affine_weight_predictions",
        "minimum_pseudo_weight_g": min(prediction_values),
        "maximum_pseudo_weight_g": max(prediction_values),
        "mean_pseudo_weight_g": mean(prediction_values),
        "median_pseudo_weight_g": median(prediction_values),
        "below_0_g_count": sum(value < 0 for value in prediction_values),
        "above_65_g_count": sum(value > 65 for value in prediction_values),
        "short_track_count": sum(bool(row["short_track"]) for row in label_rows),
        "low_point_count_below_100": sum(
            int(row["point_count"]) < 100
            for row in label_rows
            if row["point_count"] is not None
        ),
        "voxel_component_policy_counts": component_policy_counts,
        "training_rows_include_qa_flags": True,
    }
    (output_root / "qa_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    provenance = {
        **summary,
        "source_manifest": str(manifest_path),
        "source_repair_summary": str(repair_path),
        "frozen_candidates": str(candidates_path),
        "point_cloud_root": str(point_cloud_root),
        "candidate_ids": list(VGGT_IDS),
        "mask_method": "sam2_video_box_prompt_v1",
        "view_count": 8,
        "surface_method": "poisson_shape_completion",
        "voxel_resolutions": [96, 128, 160],
        "out_of_range_policy": "retain_and_flag",
        "excluded_berry_ids": [row["physical_berry_id"] for row in excluded_rows],
    }
    (output_root / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-csv", required=True)
    parser.add_argument("--repair-csv", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--point-cloud-root", required=True)
    parser.add_argument("--standard-crop-failures-csv", required=True)
    parser.add_argument("--surface-failures-csv", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
