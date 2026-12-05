"""Build grouped Dyson RGB/mask/depth crops for weight-regression experiments."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw


SOURCE_ID = "dyson_tafuro_icra2022"
LICENSE = "CC-BY-NC-SA"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def clipped_bbox(row: dict[str, str], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width, math.floor(float(row["bbox_x1"]))))
    y1 = max(0, min(height, math.floor(float(row["bbox_y1"]))))
    x2 = max(0, min(width, math.ceil(float(row["bbox_x2"]))))
    y2 = max(0, min(height, math.ceil(float(row["bbox_y2"]))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid clipped bbox for {row['physical_berry_id']}: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def annotation_mask(size: tuple[int, int], annotation: dict[str, object]) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    segmentations = annotation.get("segmentation", [])
    if not isinstance(segmentations, list):
        return mask
    for polygon in segmentations:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            continue
        points = [
            (float(polygon[index]), float(polygon[index + 1]))
            for index in range(0, len(polygon), 2)
        ]
        draw.polygon(points, fill=255)
    return mask


def build(dataset_root: Path, output_root: Path, include_nearest: bool = False) -> dict[str, object]:
    manifest_root = dataset_root / "manifests"
    measurements = {
        row["physical_berry_id"]: row
        for row in read_csv(manifest_root / "physical_berry_measurements.csv")
        if row["measurement_qc_status"] == "pass"
    }
    allowed_matches = {"point_inside_bbox"}
    if include_nearest:
        allowed_matches.add("nearest_unique_bbox")
    observations = [
        row
        for row in read_csv(manifest_root / "berry_view_observations.csv")
        if row["physical_berry_id"] in measurements
        and row["observation_qc_status"] == "pass"
        and row["annotation_match_status"] in allowed_matches
        and row["annotation_index"]
    ]
    observations.sort(
        key=lambda row: (
            row["archive"],
            row["physical_berry_id"],
            int(row["view"] or 0),
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)
    view_rows: list[dict[str, object]] = []
    archive_handles: dict[str, zipfile.ZipFile] = {}
    try:
        for row in observations:
            archive_name = row["archive"]
            if archive_name not in archive_handles:
                archive_handles[archive_name] = zipfile.ZipFile(
                    dataset_root / "raw" / "strawberry_dataset2022" / archive_name
                )
            archive = archive_handles[archive_name]
            image = Image.open(io.BytesIO(archive.read(row["rgb_member"]))).convert("RGB")
            annotation_path = dataset_root / row["annotation_path"]
            annotation_document = json.loads(annotation_path.read_text(encoding="utf-8"))
            annotations = annotation_document.get("annotations", [])
            annotation_index = int(row["annotation_index"])
            annotation = annotations[annotation_index]
            bbox = clipped_bbox(row, *image.size)
            full_mask = annotation_mask(image.size, annotation)
            crop = image.crop(bbox)
            mask_crop = full_mask.crop(bbox)
            if not np.asarray(mask_crop, dtype=np.uint8).any():
                raise ValueError(
                    f"Empty official mask for {row['physical_berry_id']} view {row['view']}"
                )

            berry_dir = output_root / "berries" / row["physical_berry_id"]
            berry_dir.mkdir(parents=True, exist_ok=True)
            stem = f"view_{int(row['view']):02d}"
            rgb_path = berry_dir / f"{stem}_rgb.png"
            mask_path = berry_dir / f"{stem}_mask.png"
            crop.save(rgb_path)
            mask_crop.save(mask_path)

            depth_path: Path | None = None
            source_depth_shape = ""
            if row["raw_depth_member"]:
                depth = np.load(
                    io.BytesIO(archive.read(row["raw_depth_member"])),
                    allow_pickle=False,
                )
                source_depth_shape = "x".join(str(value) for value in depth.shape)
                if depth.ndim == 2 and depth.shape == (image.height, image.width):
                    x1, y1, x2, y2 = bbox
                    depth_crop = depth[y1:y2, x1:x2]
                    depth_path = berry_dir / f"{stem}_realsense_raw_depth.npy"
                    np.save(depth_path, depth_crop, allow_pickle=False)

            measurement = measurements[row["physical_berry_id"]]
            mask_pixels = int(np.count_nonzero(np.asarray(mask_crop, dtype=np.uint8)))
            view_rows.append(
                {
                    "source_id": SOURCE_ID,
                    "physical_berry_id": row["physical_berry_id"],
                    "view": int(row["view"]),
                    "weight_g": float(measurement["weight_g"]),
                    "dimension_1_mm": float(measurement["dimension_1_mm"]),
                    "dimension_2_mm": float(measurement["dimension_2_mm"]),
                    "dimension_3_mm": float(measurement["dimension_3_mm"]),
                    "rgb_crop": str(rgb_path.relative_to(output_root)),
                    "mask_crop": str(mask_path.relative_to(output_root)),
                    "realsense_raw_depth_crop": (
                        str(depth_path.relative_to(output_root)) if depth_path else ""
                    ),
                    "crop_width_px": crop.width,
                    "crop_height_px": crop.height,
                    "mask_pixel_count": mask_pixels,
                    "mask_fraction": mask_pixels / (crop.width * crop.height),
                    "annotation_match_status": row["annotation_match_status"],
                    "source_archive": archive_name,
                    "source_rgb_member": row["rgb_member"],
                    "source_raw_depth_member": row["raw_depth_member"],
                    "source_depth_shape": source_depth_shape,
                    "split_group": row["physical_berry_id"],
                    "target_type": "measured_weight",
                    "license": LICENSE,
                    "commercial_use_allowed": False,
                }
            )
    finally:
        for archive in archive_handles.values():
            archive.close()

    grouped: dict[str, list[dict[str, object]]] = {}
    for row in view_rows:
        grouped.setdefault(str(row["physical_berry_id"]), []).append(row)
    berry_rows: list[dict[str, object]] = []
    for berry_id, rows in sorted(grouped.items()):
        first = rows[0]
        berry_rows.append(
            {
                "source_id": SOURCE_ID,
                "physical_berry_id": berry_id,
                "weight_g": first["weight_g"],
                "dimension_1_mm": first["dimension_1_mm"],
                "dimension_2_mm": first["dimension_2_mm"],
                "dimension_3_mm": first["dimension_3_mm"],
                "view_count": len(rows),
                "views_with_realsense_depth": sum(
                    bool(row["realsense_raw_depth_crop"]) for row in rows
                ),
                "split_group": berry_id,
                "target_type": "measured_weight",
                "license": LICENSE,
                "commercial_use_allowed": False,
            }
        )

    write_csv(output_root / "view_manifest.csv", view_rows)
    write_csv(output_root / "physical_berry_manifest.csv", berry_rows)
    summary = {
        "schema_version": "strawberry_weight_regression_corpus_v1",
        "source_id": SOURCE_ID,
        "source_dataset_root": str(dataset_root),
        "crop_policy": "exact_official_annotation_bbox_no_padding",
        "annotation_match_policy": sorted(allowed_matches),
        "measurement_qc_policy": "pass_only",
        "observation_qc_policy": "pass_only",
        "physical_berry_count": len(berry_rows),
        "view_count": len(view_rows),
        "views_with_realsense_depth": sum(
            bool(row["realsense_raw_depth_crop"]) for row in view_rows
        ),
        "license": LICENSE,
        "commercial_use_allowed": False,
        "note": (
            "RealSense depth is a source sensor modality, not an Apple Depth Pro "
            "prediction; keep modality identity explicit in every experiment."
        ),
    }
    (output_root / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--include-nearest", action="store_true")
    args = parser.parse_args()
    summary = build(
        args.dataset_root.resolve(),
        args.output_root.resolve(),
        include_nearest=args.include_nearest,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
