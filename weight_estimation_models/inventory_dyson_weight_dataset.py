#!/usr/bin/env python3
"""Inventory the official Dyson archives without modifying or extracting them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import re
import zipfile

import numpy as np


MODALITY_SUFFIXES = (
    "_bgremoved.png",
    "_odepth.png",
    "_pdepth.png",
    "_rdepth.npy",
    "_label.npy",
    "_pc.ply",
    "_rgb.png",
    ".json",
)
SAMPLE_RE = re.compile(r"^(?P<stem>.+)_(?P<view>[123])$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_member(member: str) -> tuple[str, str] | None:
    for suffix in MODALITY_SUFFIXES:
        if member.endswith(suffix):
            return member[: -len(suffix)], suffix
    return None


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def match_points_to_annotations(
    points: list[tuple[float, float]], annotations: list[dict[str, object]]
) -> list[tuple[int | None, str]]:
    """Greedily make unique point-to-box matches, strongly preferring containment."""

    candidates: list[tuple[float, int, int, bool]] = []
    for point_index, (x, y) in enumerate(points):
        for annotation_index, annotation in enumerate(annotations):
            bbox = annotation.get("bbox", [])
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = (float(value) for value in bbox)
            width = max(x2 - x1, 1.0)
            height = max(y2 - y1, 1.0)
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            inside = x1 <= x <= x2 and y1 <= y <= y2
            normalized_distance = (
                ((x - center_x) / width) ** 2 + ((y - center_y) / height) ** 2
            )
            cost = normalized_distance + (0.0 if inside else 100.0)
            candidates.append((cost, point_index, annotation_index, inside))

    matched_points: set[int] = set()
    matched_annotations: set[int] = set()
    result: list[tuple[int | None, str]] = [
        (None, "annotation_unavailable") for _ in points
    ]
    for _, point_index, annotation_index, inside in sorted(candidates):
        if point_index in matched_points or annotation_index in matched_annotations:
            continue
        matched_points.add(point_index)
        matched_annotations.add(annotation_index)
        result[point_index] = (
            annotation_index,
            "point_inside_bbox" if inside else "nearest_unique_bbox",
        )
    return result


def build_inventory(dataset_root: Path) -> dict[str, object]:
    raw_dir = dataset_root / "raw" / "strawberry_dataset2022"
    annotation_root = dataset_root / "annotations" / "extracted" / "dyson_annotations"
    manifest_dir = dataset_root / "manifests"
    zip_paths = sorted(raw_dir.glob("*.zip"))
    if not zip_paths:
        raise FileNotFoundError(f"No ZIP archives found in {raw_dir}")

    archive_rows: list[dict[str, object]] = []
    capture_rows: list[dict[str, object]] = []
    measurement_rows: list[dict[str, object]] = []
    observation_rows: list[dict[str, object]] = []
    anomaly_rows: list[dict[str, object]] = []
    checksums: list[str] = []

    for archive_path in zip_paths:
        checksum = sha256(archive_path)
        checksums.append(f"{checksum}  {archive_path.relative_to(dataset_root)}")
        suffix_counts: Counter[str] = Counter()
        label_schema_counts: Counter[str] = Counter()

        with zipfile.ZipFile(archive_path) as archive:
            members = [
                name
                for name in archive.namelist()
                if not name.endswith("/")
                and not name.startswith("__MACOSX/")
                and not name.endswith("/.DS_Store")
            ]
            sample_members: dict[str, dict[str, str]] = {}
            for member in members:
                parsed = split_member(member)
                if parsed is None:
                    suffix_counts["other"] += 1
                    continue
                sample_prefix, suffix = parsed
                suffix_counts[suffix] += 1
                sample_members.setdefault(sample_prefix, {})[suffix] = member

            for sample_prefix, modalities in sorted(sample_members.items()):
                rgb_member = modalities.get("_rgb.png")
                if rgb_member is None:
                    continue
                parts = Path(sample_prefix).parts
                if len(parts) < 3:
                    anomaly_rows.append(
                        {
                            "archive": archive_path.name,
                            "member": rgb_member,
                            "issue": "unexpected_sample_path",
                            "details": sample_prefix,
                        }
                    )
                    continue
                partition, capture_group = parts[0], parts[1]
                filename_stem = parts[-1]
                match = SAMPLE_RE.match(filename_stem)
                view = match.group("view") if match else ""
                annotation_name = f"{filename_stem}_keypoint.json"
                annotation_path = annotation_root / partition / capture_group / annotation_name
                label_member = modalities.get("_label.npy", "")
                label_rows = 0
                label_columns = 0
                label_array = np.empty((0, 0), dtype=np.float32)
                if label_member:
                    label_array = np.load(
                        io.BytesIO(archive.read(label_member)), allow_pickle=False
                    )
                    if label_array.ndim == 2:
                        label_rows, label_columns = label_array.shape
                        label_schema_counts[f"{label_columns}_columns"] += label_rows
                    elif label_array.size == 0:
                        label_schema_counts["empty"] += 1
                    else:
                        label_schema_counts[f"shape_{label_array.shape}"] += 1

                    if label_array.ndim == 2 and label_columns == 7:
                        for values in label_array:
                            berry_index = int(values[0])
                            weight_g = float(values[1])
                            dimensions_mm = [float(value) for value in values[2:5]]
                            qc_notes: list[str] = []
                            if weight_g <= 0 or weight_g > 80:
                                qc_notes.append("implausible_weight_g")
                            if any(value <= 0 or value > 80 for value in dimensions_mm):
                                qc_notes.append("implausible_dimension_mm")
                            measurement_rows.append(
                                {
                                    "source_id": "dyson_tafuro_icra2022",
                                    "physical_berry_id": (
                                        f"dyson_{partition}_{capture_group}_b{berry_index:03d}"
                                    ),
                                    "partition": partition,
                                    "capture_group": capture_group,
                                    "berry_index": berry_index,
                                    "reference_view": view,
                                    "weight_g": weight_g,
                                    "dimension_1_mm": dimensions_mm[0],
                                    "dimension_2_mm": dimensions_mm[1],
                                    "dimension_3_mm": dimensions_mm[2],
                                    "point_x_px": float(values[5]),
                                    "point_y_px": float(values[6]),
                                    "measurement_qc_status": (
                                        "review_required" if qc_notes else "pass"
                                    ),
                                    "measurement_qc_notes": ";".join(qc_notes),
                                    "archive": archive_path.name,
                                    "rgb_member": rgb_member,
                                    "raw_depth_member": modalities.get("_rdepth.npy", ""),
                                    "point_cloud_member": modalities.get("_pc.ply", ""),
                                    "background_removed_member": modalities.get(
                                        "_bgremoved.png", ""
                                    ),
                                    "label_member": label_member,
                                    "annotation_path": str(
                                        annotation_path.relative_to(dataset_root)
                                    )
                                    if annotation_path.exists()
                                    else "",
                                }
                            )
                    elif label_array.size == 0:
                        anomaly_rows.append(
                            {
                                "archive": archive_path.name,
                                "member": label_member,
                                "issue": "empty_label_array",
                                "details": str(label_array.shape),
                            }
                        )
                    elif not (label_array.ndim == 2 and label_columns == 3):
                        anomaly_rows.append(
                            {
                                "archive": archive_path.name,
                                "member": label_member,
                                "issue": "nonstandard_label_schema",
                                "details": json.dumps(label_array.tolist()),
                            }
                        )

                annotation_data: list[dict[str, object]] = []
                if annotation_path.exists():
                    loaded_annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
                    candidate_annotations = loaded_annotation.get("annotations", [])
                    if isinstance(candidate_annotations, list):
                        annotation_data = [
                            value for value in candidate_annotations if isinstance(value, dict)
                        ]
                observation_values: list[dict[str, object]] = []
                if label_array.ndim == 2 and label_columns in {3, 7}:
                    for values in label_array:
                        berry_index = int(values[0])
                        point_x, point_y = (
                            (float(values[5]), float(values[6]))
                            if label_columns == 7
                            else (float(values[1]), float(values[2]))
                        )
                        observation_values.append(
                            {
                                "berry_index": berry_index,
                                "point_x_px": point_x,
                                "point_y_px": point_y,
                                "observation_qc_status": "pass",
                                "observation_qc_notes": "",
                                "label_schema": (
                                    "measurement_and_coordinates"
                                    if label_columns == 7
                                    else "coordinates_only"
                                ),
                            }
                        )
                grouped_observations: dict[int, list[dict[str, object]]] = {}
                for observation in observation_values:
                    grouped_observations.setdefault(
                        int(observation["berry_index"]), []
                    ).append(observation)
                deduplicated_observations: list[dict[str, object]] = []
                for berry_index, berry_observations in grouped_observations.items():
                    coordinates = {
                        (
                            float(value["point_x_px"]),
                            float(value["point_y_px"]),
                        )
                        for value in berry_observations
                    }
                    if len(berry_observations) > 1 and len(coordinates) == 1:
                        anomaly_rows.append(
                            {
                                "archive": archive_path.name,
                                "member": label_member,
                                "issue": "duplicate_label_row_exact",
                                "details": json.dumps(
                                    {
                                        "berry_index": berry_index,
                                        "coordinates": list(coordinates)[0],
                                        "row_count": len(berry_observations),
                                    }
                                ),
                            }
                        )
                        deduplicated_observations.append(berry_observations[0])
                    else:
                        if len(berry_observations) > 1:
                            anomaly_rows.append(
                                {
                                    "archive": archive_path.name,
                                    "member": label_member,
                                    "issue": "duplicate_berry_index_conflicting_coordinates",
                                    "details": json.dumps(
                                        {
                                            "berry_index": berry_index,
                                            "coordinates": sorted(coordinates),
                                        }
                                    ),
                                }
                            )
                            for observation in berry_observations:
                                observation["observation_qc_status"] = "review_required"
                                observation["observation_qc_notes"] = (
                                    "duplicate_berry_index_conflicting_coordinates"
                                )
                        deduplicated_observations.extend(berry_observations)
                observation_values = deduplicated_observations
                matches = match_points_to_annotations(
                    [
                        (float(value["point_x_px"]), float(value["point_y_px"]))
                        for value in observation_values
                    ],
                    annotation_data,
                )
                for observation, (annotation_index, match_status) in zip(
                    observation_values, matches
                ):
                    matched_annotation = (
                        annotation_data[annotation_index]
                        if annotation_index is not None
                        else {}
                    )
                    bbox = matched_annotation.get("bbox", ["", "", "", ""])
                    if not isinstance(bbox, list) or len(bbox) != 4:
                        bbox = ["", "", "", ""]
                    berry_index = int(observation["berry_index"])
                    observation_rows.append(
                        {
                            "source_id": "dyson_tafuro_icra2022",
                            "physical_berry_id": (
                                f"dyson_{partition}_{capture_group}_b{berry_index:03d}"
                            ),
                            "partition": partition,
                            "capture_group": capture_group,
                            "berry_index": berry_index,
                            "view": view,
                            "label_schema": observation["label_schema"],
                            "observation_qc_status": observation[
                                "observation_qc_status"
                            ],
                            "observation_qc_notes": observation[
                                "observation_qc_notes"
                            ],
                            "point_x_px": observation["point_x_px"],
                            "point_y_px": observation["point_y_px"],
                            "annotation_index": (
                                annotation_index if annotation_index is not None else ""
                            ),
                            "annotation_match_status": match_status,
                            "bbox_x1": bbox[0],
                            "bbox_y1": bbox[1],
                            "bbox_x2": bbox[2],
                            "bbox_y2": bbox[3],
                            "archive": archive_path.name,
                            "rgb_member": rgb_member,
                            "raw_depth_member": modalities.get("_rdepth.npy", ""),
                            "point_cloud_member": modalities.get("_pc.ply", ""),
                            "background_removed_member": modalities.get(
                                "_bgremoved.png", ""
                            ),
                            "label_member": label_member,
                            "annotation_path": str(
                                annotation_path.relative_to(dataset_root)
                            )
                            if annotation_path.exists()
                            else "",
                        }
                    )

                capture_rows.append(
                    {
                        "source_id": "dyson_tafuro_icra2022",
                        "sample_id": filename_stem,
                        "partition": partition,
                        "capture_group": capture_group,
                        "view": view,
                        "archive": archive_path.name,
                        "rgb_member": rgb_member,
                        "raw_depth_member": modalities.get("_rdepth.npy", ""),
                        "point_cloud_member": modalities.get("_pc.ply", ""),
                        "background_removed_member": modalities.get(
                            "_bgremoved.png", ""
                        ),
                        "colorized_depth_o_member": modalities.get("_odepth.png", ""),
                        "colorized_depth_p_member": modalities.get("_pdepth.png", ""),
                        "label_member": label_member,
                        "label_rows": label_rows,
                        "label_columns": label_columns,
                        "annotation_path": str(annotation_path.relative_to(dataset_root))
                        if annotation_path.exists()
                        else "",
                    }
                )

            archive_rows.append(
                {
                    "archive": archive_path.name,
                    "bytes": archive_path.stat().st_size,
                    "sha256": checksum,
                    "data_members": len(members),
                    "rgb_files": suffix_counts["_rgb.png"],
                    "raw_depth_files": suffix_counts["_rdepth.npy"],
                    "point_cloud_files": suffix_counts["_pc.ply"],
                    "label_files": suffix_counts["_label.npy"],
                    "weight_measurement_rows_7_columns": label_schema_counts["7_columns"],
                    "coordinate_only_rows_3_columns": label_schema_counts["3_columns"],
                    "empty_label_files": label_schema_counts["empty"],
                }
            )

    write_csv(
        manifest_dir / "archive_inventory.csv",
        list(archive_rows[0]),
        archive_rows,
    )
    write_csv(
        manifest_dir / "capture_manifest.csv",
        list(capture_rows[0]),
        capture_rows,
    )
    write_csv(
        manifest_dir / "physical_berry_measurements.csv",
        list(measurement_rows[0]),
        measurement_rows,
    )
    write_csv(
        manifest_dir / "berry_view_observations.csv",
        list(observation_rows[0]),
        observation_rows,
    )
    write_csv(
        manifest_dir / "label_anomalies.csv",
        ["archive", "member", "issue", "details"],
        anomaly_rows,
    )
    (manifest_dir / "checksums.sha256").write_text(
        "\n".join(checksums) + "\n", encoding="utf-8"
    )

    summary = {
        "archives": len(archive_rows),
        "compressed_bytes": sum(int(row["bytes"]) for row in archive_rows),
        "capture_rows": len(capture_rows),
        "officially_annotated_capture_rows": sum(
            bool(row["annotation_path"]) for row in capture_rows
        ),
        "capture_rows_with_raw_depth": sum(
            bool(row["raw_depth_member"]) for row in capture_rows
        ),
        "unambiguous_physical_berry_measurements": len(measurement_rows),
        "berry_view_observations": len(observation_rows),
        "physical_berries_with_view_observations": len(
            {row["physical_berry_id"] for row in observation_rows}
        ),
        "view_observations_with_matched_annotation_bbox": sum(
            row["annotation_index"] != "" for row in observation_rows
        ),
        "view_observations_using_nearest_bbox": sum(
            row["annotation_match_status"] == "nearest_unique_bbox"
            for row in observation_rows
        ),
        "view_observations_passing_qc": sum(
            row["observation_qc_status"] == "pass" for row in observation_rows
        ),
        "measurements_passing_basic_value_qc": sum(
            row["measurement_qc_status"] == "pass" for row in measurement_rows
        ),
        "measurements_requiring_value_review": sum(
            row["measurement_qc_status"] != "pass" for row in measurement_rows
        ),
        "label_anomalies": len(anomaly_rows),
        "note": (
            "Seven-column rows are normalized as berry index, weight, three "
            "physical dimensions, and two image coordinates. Three-column rows "
            "are coordinate-only views and are not duplicated as measurements."
        ),
    }
    (manifest_dir / "inventory_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Path to the dyson_tafuro_icra2022 directory",
    )
    args = parser.parse_args()
    print(json.dumps(build_inventory(args.dataset_root.resolve()), indent=2))


if __name__ == "__main__":
    main()
