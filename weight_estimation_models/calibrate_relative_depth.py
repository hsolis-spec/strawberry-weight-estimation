"""Calibration helpers for turning pixels/relative depth into metric scale.

These helpers are intentionally simple. They are a starting point for testing
capture protocols, not a final scientific calibration system.
"""

from __future__ import annotations

import argparse
from math import dist
from pathlib import Path

from depth_metadata_schema import CalibrationMetadata, save_json


def meters_per_pixel_from_points(
    known_length_m: float,
    point_a_xy: tuple[float, float],
    point_b_xy: tuple[float, float],
) -> float:
    """Calculate meters per pixel from a known real-world length in an image."""
    pixel_length = dist(point_a_xy, point_b_xy)
    if pixel_length <= 0:
        raise ValueError("Reference pixel length must be greater than zero.")
    return known_length_m / pixel_length


def make_reference_calibration(
    known_length_m: float,
    point_a_xy: tuple[float, float],
    point_b_xy: tuple[float, float],
    reference_depth_value: float | None = None,
    density_g_per_cm3: float = 1.14643,
    notes: str | None = None,
) -> CalibrationMetadata:
    pixel_length = dist(point_a_xy, point_b_xy)
    return CalibrationMetadata(
        calibration_method="known_reference_length",
        meters_per_pixel_at_reference=known_length_m / pixel_length,
        reference_depth_value=reference_depth_value,
        known_reference_length_m=known_length_m,
        reference_pixel_length=pixel_length,
        assumed_density_g_per_cm3=density_g_per_cm3,
        notes=notes,
    )


def parse_xy(value: str) -> tuple[float, float]:
    x_text, y_text = value.split(",", maxsplit=1)
    return float(x_text), float(y_text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create simple metric calibration metadata.")
    parser.add_argument("--known-length-m", type=float, required=True)
    parser.add_argument("--point-a", type=parse_xy, required=True, help="x,y pixel coordinate")
    parser.add_argument("--point-b", type=parse_xy, required=True, help="x,y pixel coordinate")
    parser.add_argument("--reference-depth-value", type=float, default=None)
    parser.add_argument("--density-g-per-cm3", type=float, default=1.14643)
    parser.add_argument("--output", default="runs/weight_estimation/calibration/calibration.json")
    args = parser.parse_args()

    calibration = make_reference_calibration(
        known_length_m=args.known_length_m,
        point_a_xy=args.point_a,
        point_b_xy=args.point_b,
        reference_depth_value=args.reference_depth_value,
        density_g_per_cm3=args.density_g_per_cm3,
    )
    save_json(calibration, Path(args.output))
    print(f"Saved calibration metadata to {args.output}")
    print(f"meters_per_pixel_at_reference={calibration.meters_per_pixel_at_reference:.8f}")


if __name__ == "__main__":
    main()
