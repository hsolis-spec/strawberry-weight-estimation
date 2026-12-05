"""Estimate strawberry volume and weight from detector boxes plus calibration.

This is a first-pass geometric estimator. It treats each strawberry as an
ellipsoid and should be validated before use in real reporting.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from depth_metadata_schema import load_json


def estimate_from_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    meters_per_pixel: float | None,
    density_g_per_cm3: float,
    density_uncertainty_g_per_cm3: float | None,
    thickness_ratio: float,
) -> dict[str, float | str]:
    width_px = max(0.0, x2 - x1)
    height_px = max(0.0, y2 - y1)
    relative_area_px2 = width_px * height_px

    if meters_per_pixel is None:
        return {
            "width_px": width_px,
            "height_px": height_px,
            "relative_area_px2": relative_area_px2,
            "relative_volume_index": relative_area_px2 * math.sqrt(relative_area_px2) if relative_area_px2 else 0.0,
            "estimated_volume_cm3": "",
            "estimated_weight_g": "",
            "estimated_weight_uncertainty_g": "",
        }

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
        "width_px": width_px,
        "height_px": height_px,
        "relative_area_px2": relative_area_px2,
        "relative_volume_index": "",
        "estimated_volume_cm3": volume_cm3,
        "estimated_weight_g": weight_g,
        "estimated_weight_uncertainty_g": weight_uncertainty_g,
    }


def estimate_weights(
    detections_csv: Path,
    output_csv: Path,
    calibration_json: Path | None = None,
    fallback_density_g_per_cm3: float = 1.14643,
    thickness_ratio: float = 0.75,
) -> None:
    calibration = load_json(calibration_json) if calibration_json else {}
    meters_per_pixel = calibration.get("meters_per_pixel_at_reference")
    density = calibration.get("assumed_density_g_per_cm3", fallback_density_g_per_cm3)
    density_uncertainty = calibration.get("assumed_density_uncertainty_g_per_cm3", 0.031577)

    with detections_csv.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        input_rows = list(reader)
        original_fields = reader.fieldnames or []

    output_fields = original_fields + [
        "width_px",
        "height_px",
        "relative_area_px2",
        "relative_volume_index",
        "estimated_volume_cm3",
        "estimated_weight_g",
        "estimated_weight_uncertainty_g",
    ]

    output_rows = []
    for row in input_rows:
        estimates = estimate_from_box(
            x1=float(row["x1"]),
            y1=float(row["y1"]),
            x2=float(row["x2"]),
            y2=float(row["y2"]),
            meters_per_pixel=meters_per_pixel,
            density_g_per_cm3=float(density),
            density_uncertainty_g_per_cm3=(
                float(density_uncertainty) if density_uncertainty not in (None, "") else None
            ),
            thickness_ratio=thickness_ratio,
        )
        output_rows.append({**row, **estimates})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"Saved {len(output_rows)} weight estimates to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate strawberry volume/weight from detection boxes.")
    parser.add_argument("--detections-csv", default="runs/weight_estimation/detections/strawberry_detections.csv")
    parser.add_argument("--calibration-json", default=None)
    parser.add_argument("--output-csv", default="runs/weight_estimation/weight_estimates/strawberry_weight_estimates.csv")
    parser.add_argument("--density-g-per-cm3", type=float, default=1.14643)
    parser.add_argument("--thickness-ratio", type=float, default=0.75)
    args = parser.parse_args()

    estimate_weights(
        detections_csv=Path(args.detections_csv),
        output_csv=Path(args.output_csv),
        calibration_json=Path(args.calibration_json) if args.calibration_json else None,
        fallback_density_g_per_cm3=args.density_g_per_cm3,
        thickness_ratio=args.thickness_ratio,
    )


if __name__ == "__main__":
    main()
