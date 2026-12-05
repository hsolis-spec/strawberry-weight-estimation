"""Estimate strawberry weight from tracked boxes plus Depth Pro metric depth.

Depth Pro predicts depth in meters and an estimated focal length in pixels.
For each detected/tracked strawberry box, this script samples the median depth
inside the box and converts pixel dimensions to metric dimensions with:

    meters_per_pixel ~= depth_m / focal_length_px

The strawberry is then approximated as an ellipsoid. This is still a prototype
geometry model, but unlike the older placeholder estimator it uses per-frame,
per-object monocular metric depth instead of one global meters-per-pixel value.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.depth_metadata_schema import load_json  # noqa: E402


def to_float(value, default: float | None = None) -> float | None:
    if value in (None, ""):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_depth_lookup(metadata_json: Path) -> list[dict]:
    records = load_json(metadata_json)
    if not isinstance(records, list):
        raise ValueError(f"Depth metadata must be a list: {metadata_json}")
    usable = [
        record
        for record in records
        if record.get("metric_depth_path") and record.get("frame_index") is not None
    ]
    if not usable:
        raise ValueError(f"No metric Depth Pro records found in {metadata_json}")
    return sorted(usable, key=lambda record: int(record["frame_index"]))


def nearest_depth_record(depth_records: list[dict], frame_index: int) -> dict:
    return min(depth_records, key=lambda record: abs(int(record["frame_index"]) - frame_index))


def median_depth_in_box(
    depth_m: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    source_width: int,
    source_height: int,
    inner_fraction: float,
) -> float | None:
    depth_height, depth_width = depth_m.shape[:2]
    x_scale = depth_width / source_width
    y_scale = depth_height / source_height

    box_width = max(0.0, x2 - x1)
    box_height = max(0.0, y2 - y1)
    inset_x = box_width * (1.0 - inner_fraction) / 2.0
    inset_y = box_height * (1.0 - inner_fraction) / 2.0

    left = int(max(0, math.floor((x1 + inset_x) * x_scale)))
    top = int(max(0, math.floor((y1 + inset_y) * y_scale)))
    right = int(min(depth_width, math.ceil((x2 - inset_x) * x_scale)))
    bottom = int(min(depth_height, math.ceil((y2 - inset_y) * y_scale)))
    if right <= left or bottom <= top:
        return None

    patch = depth_m[top:bottom, left:right]
    finite = patch[np.isfinite(patch) & (patch > 0)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


def ellipsoid_estimate(
    width_px: float,
    height_px: float,
    depth_m: float | None,
    focal_length_px: float | None,
    density_g_per_cm3: float,
    density_uncertainty_g_per_cm3: float | None,
    thickness_ratio: float,
) -> dict[str, float | str]:
    relative_area_px2 = width_px * height_px
    relative_volume_index = relative_area_px2 * math.sqrt(relative_area_px2) if relative_area_px2 else 0.0
    if depth_m is None or focal_length_px is None or focal_length_px <= 0:
        return {
            "depth_median_m": "" if depth_m is None else depth_m,
            "focallength_px": "" if focal_length_px is None else focal_length_px,
            "meters_per_pixel": "",
            "relative_area_px2": relative_area_px2,
            "relative_volume_index": relative_volume_index,
            "estimated_volume_cm3": "",
            "estimated_weight_g": "",
            "estimated_weight_uncertainty_g": "",
        }

    meters_per_pixel = depth_m / focal_length_px
    width_m = width_px * meters_per_pixel
    height_m = height_px * meters_per_pixel
    thickness_m = min(width_m, height_m) * thickness_ratio
    volume_m3 = (4.0 / 3.0) * math.pi * (width_m / 2.0) * (height_m / 2.0) * (thickness_m / 2.0)
    volume_cm3 = volume_m3 * 1_000_000.0
    weight_g = volume_cm3 * density_g_per_cm3
    weight_uncertainty_g = (
        volume_cm3 * density_uncertainty_g_per_cm3
        if density_uncertainty_g_per_cm3 is not None
        else ""
    )
    return {
        "depth_median_m": depth_m,
        "focallength_px": focal_length_px,
        "meters_per_pixel": meters_per_pixel,
        "relative_area_px2": relative_area_px2,
        "relative_volume_index": relative_volume_index,
        "estimated_volume_cm3": volume_cm3,
        "estimated_weight_g": weight_g,
        "estimated_weight_uncertainty_g": weight_uncertainty_g,
    }


def estimate_weights_from_depth_pro(
    detections_csv: Path,
    depth_metadata_json: Path,
    output_csv: Path,
    source_width: int,
    source_height: int,
    density_g_per_cm3: float,
    density_uncertainty_g_per_cm3: float | None,
    thickness_ratio: float,
    inner_box_fraction: float,
) -> None:
    depth_records = build_depth_lookup(depth_metadata_json)
    depth_cache: dict[str, np.ndarray] = {}

    with detections_csv.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        input_fields = reader.fieldnames or []

    output_fields = input_fields + [
        "depth_frame_index",
        "depth_frame_delta",
        "depth_median_m",
        "focallength_px",
        "meters_per_pixel",
        "width_px",
        "height_px",
        "relative_area_px2",
        "relative_volume_index",
        "estimated_volume_cm3",
        "estimated_weight_g",
        "estimated_weight_uncertainty_g",
        "weight_estimation_method",
        "assumed_density_g_per_cm3",
        "assumed_density_uncertainty_g_per_cm3",
        "thickness_ratio",
    ]

    output_rows = []
    for row in rows:
        frame_index = int(row["frame_index"])
        x1 = float(row["x1"])
        y1 = float(row["y1"])
        x2 = float(row["x2"])
        y2 = float(row["y2"])
        width_px = max(0.0, x2 - x1)
        height_px = max(0.0, y2 - y1)

        depth_record = nearest_depth_record(depth_records, frame_index)
        depth_path = str(depth_record["metric_depth_path"])
        if depth_path not in depth_cache:
            depth_cache[depth_path] = np.load(depth_path)
        depth_m = depth_cache[depth_path]

        median_depth = median_depth_in_box(
            depth_m,
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            source_width=source_width,
            source_height=source_height,
            inner_fraction=inner_box_fraction,
        )
        focal_length_px = to_float(depth_record.get("focallength_px"))
        estimates = ellipsoid_estimate(
            width_px=width_px,
            height_px=height_px,
            depth_m=median_depth,
            focal_length_px=focal_length_px,
            density_g_per_cm3=density_g_per_cm3,
            density_uncertainty_g_per_cm3=density_uncertainty_g_per_cm3,
            thickness_ratio=thickness_ratio,
        )
        output_rows.append(
            {
                **row,
                "depth_frame_index": int(depth_record["frame_index"]),
                "depth_frame_delta": frame_index - int(depth_record["frame_index"]),
                "width_px": width_px,
                "height_px": height_px,
                **estimates,
                "weight_estimation_method": "depth_pro_metric_depth_box_ellipsoid",
                "assumed_density_g_per_cm3": density_g_per_cm3,
                "assumed_density_uncertainty_g_per_cm3": (
                    "" if density_uncertainty_g_per_cm3 is None else density_uncertainty_g_per_cm3
                ),
                "thickness_ratio": thickness_ratio,
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Saved {len(output_rows)} Depth Pro weight estimates to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate strawberry weight from Depth Pro and tracked boxes.")
    parser.add_argument("--detections-csv", required=True)
    parser.add_argument("--depth-metadata-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--source-width", type=int, default=1920)
    parser.add_argument("--source-height", type=int, default=1080)
    parser.add_argument("--density-g-per-cm3", type=float, default=1.14643)
    parser.add_argument("--density-uncertainty-g-per-cm3", type=float, default=0.031577)
    parser.add_argument("--thickness-ratio", type=float, default=0.75)
    parser.add_argument("--inner-box-fraction", type=float, default=0.70)
    args = parser.parse_args()

    estimate_weights_from_depth_pro(
        detections_csv=Path(args.detections_csv),
        depth_metadata_json=Path(args.depth_metadata_json),
        output_csv=Path(args.output_csv),
        source_width=args.source_width,
        source_height=args.source_height,
        density_g_per_cm3=args.density_g_per_cm3,
        density_uncertainty_g_per_cm3=args.density_uncertainty_g_per_cm3,
        thickness_ratio=args.thickness_ratio,
        inner_box_fraction=args.inner_box_fraction,
    )


if __name__ == "__main__":
    main()
