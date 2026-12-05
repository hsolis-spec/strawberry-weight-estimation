"""Evaluate all 1,591 frozen weight candidates on LS001-LS014.

No coefficient, calibration equation, density draw, or pruning decision is fit
on the development berries.  This script only applies the previously frozen
candidate definitions to newly generated pipeline features.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.build_pruned_weight_candidate_registry import huber_loss
from weight_estimation_models.plot_final_pruned_candidate_performance import (
    FAMILY_LABELS,
    plot_candidate_map,
)
from weight_estimation_models.run_deterministic_slice_depth_scale_experiment import (
    aggregate_geometry,
)


DEFAULT_REGISTRY = (
    PROJECT_ROOT / "reports/final_pruned_weight_candidates_nov7/candidate_registry.csv"
)
DEFAULT_INPUT_ROOT = PROJECT_ROOT / "reports/weight_candidate_dev_evaluation_nov9"
DEFAULT_CALIBRATION_ROOT = PROJECT_ROOT
HUBER_DELTA_G = 5.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def calibrated_volume(native_value: float, calibration: dict[str, Any]) -> float:
    return (
        native_value * float(calibration["volume_multiplier_ml_per_native_unit_cubed"])
        + float(calibration.get("volume_intercept_ml", 0.0))
    )


def direct_weight(x: float, y: float, coefficients: dict[str, float]) -> float:
    return (
        coefficients["a"] * x**2
        + coefficients["b"] * x
        + coefficients["c"] * y**2
        + coefficients["d"] * y
        + coefficients["e"] * x * y
        + coefficients["f"]
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    registry_path = Path(args.registry).resolve()
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    calibration_root = Path(args.calibration_root).resolve()
    registry = read_csv(registry_path)
    measurements = {
        row["physical_berry_id"]: float(row["recorded_weight_g"])
        for row in read_csv(input_root / "inputs/ls_weight_dev_measurements.csv")
    }
    berry_ids = sorted(measurements)
    if berry_ids != [f"LS{index:03d}" for index in range(1, 15)]:
        raise RuntimeError(f"Expected LS001-LS014, found {berry_ids}")
    if len(registry) != 1591:
        raise RuntimeError(f"Expected 1,591 frozen candidates, found {len(registry):,}")

    red_coefficients, _ = aggregate_geometry(
        read_csv(
            input_root
            / "inference/geometry/red_contour_per_observation_geometry_variants.csv"
        ),
        slice_widths=(1.0, 2.0, 3.0),
    )
    sam2_coefficients, _ = aggregate_geometry(
        read_csv(
            input_root / "inference/geometry/sam2_per_observation_geometry_variants.csv"
        ),
        slice_widths=(3.0,),
    )

    surface_rows = {
        row["physical_berry_id"]: row
        for row in read_csv(input_root / "inference/vggt/surfaces/volume_summary.csv")
    }
    repair_rows = {
        row["physical_berry_id"]: row
        for row in read_csv(input_root / "inference/vggt/repair/repair_volume_summary.csv")
    }
    feature_rows = {
        row["physical_berry_id"]: row
        for row in read_csv(
            input_root
            / "inference/direct_features/sam2_max_area_masked_depth_features.csv"
        )
    }
    for name, values in (
        ("VGGT surfaces", surface_rows),
        ("VGGT voxel repairs", repair_rows),
        ("direct SAM2 features", feature_rows),
    ):
        missing = sorted(set(berry_ids) - set(values))
        if missing:
            raise RuntimeError(f"{name} missing dev berries: {missing}")

    original_root = (
        calibration_root / "reports/sam2_vggt_volume_calibrated_oct29/vggt"
    )
    repair_root = (
        calibration_root / "reports/vggt_repair_sam3d_objects_nov2/vggt_repair"
    )
    final_root = calibration_root / "reports/final_weight_prototypes_nov5"
    calibration_specs = {
        "vggt_convex_hull_zero_intercept": (
            "surface",
            "convex_hull_native_volume",
            read_json(original_root / "convex_hull_volume_scale_calibration.json"),
        ),
        "vggt_convex_hull_affine": (
            "surface",
            "convex_hull_native_volume",
            read_json(original_root / "convex_hull_affine_volume_calibration.json"),
        ),
    }
    for resolution in (96, 128, 160):
        for fit_name in ("zero_intercept", "affine"):
            family = f"vggt_voxel{resolution:03d}_{fit_name}"
            calibration_specs[family] = (
                "repair",
                f"voxel_{resolution:03d}_native_volume",
                read_json(
                    repair_root
                    / f"voxel_{resolution:03d}_native_volume_{fit_name}_calibration.json"
                ),
            )
    quadratic = read_json(final_root / "vggt_voxel160_quadratic.json")
    direct_model = read_json(final_root / "sam2_area_depthpro_huber_weight.json")

    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    for candidate in registry:
        candidate_id = candidate["candidate_id"]
        family = candidate["family"]
        parameters = json.loads(candidate["parameters_json"])
        predicted_by_berry: dict[str, float] = {}

        if family.startswith("red_contour_") or family.startswith("sam2_"):
            variant = (
                float(parameters["slice_width_px"]),
                parameters["depth_statistic"],
                parameters["track_aggregation"],
            )
            source = sam2_coefficients if family.startswith("sam2_") else red_coefficients
            if variant not in source:
                raise RuntimeError(f"Missing geometry variant {variant} for {family}")
            coefficients = source[variant]
            for berry_id in berry_ids:
                base = float(coefficients[berry_id])
                volume = base * float(parameters["hidden_thickness_ratio_alpha"])
                if "depth_multiplier" in parameters:
                    volume *= float(parameters["depth_multiplier"]) ** 3
                predicted_by_berry[berry_id] = volume * float(
                    parameters["density_g_per_ml"]
                )
        elif family in calibration_specs:
            row_source, native_column, calibration = calibration_specs[family]
            source_rows = surface_rows if row_source == "surface" else repair_rows
            density = float(parameters["density_g_per_ml"])
            for berry_id in berry_ids:
                native = float(source_rows[berry_id][native_column])
                predicted_by_berry[berry_id] = calibrated_volume(native, calibration) * density
        elif family == "vggt_voxel160_quadratic":
            coefficients = quadratic["raw_coefficients"]
            density = float(parameters["density_g_per_ml"])
            for berry_id in berry_ids:
                native = float(repair_rows[berry_id]["voxel_160_native_volume"])
                volume = (
                    float(coefficients["a"]) * native**2
                    + float(coefficients["b"]) * native
                    + float(coefficients["c"])
                )
                predicted_by_berry[berry_id] = volume * density
        elif family == "direct_sam2_area_depthpro_huber_weight":
            coefficients = direct_model["raw_coefficients"]
            for berry_id in berry_ids:
                features = feature_rows[berry_id]
                predicted_by_berry[berry_id] = direct_weight(
                    float(features["sam2_mask_area_px"]),
                    float(features["median_masked_depth_pro_m"]),
                    coefficients,
                )
        else:
            raise RuntimeError(f"Unsupported frozen family: {family}")

        if set(predicted_by_berry) != set(berry_ids):
            raise RuntimeError(f"Incomplete prediction coverage for {candidate_id}")
        residuals: list[float] = []
        for berry_id in berry_ids:
            predicted = float(predicted_by_berry[berry_id])
            truth = measurements[berry_id]
            residual = predicted - truth
            if not np.isfinite(predicted):
                raise RuntimeError(f"Non-finite prediction for {candidate_id}, {berry_id}")
            residuals.append(residual)
            predictions.append(
                {
                    "candidate_id": candidate_id,
                    "family": family,
                    "physical_berry_id": berry_id,
                    "recorded_weight_g": truth,
                    "predicted_weight_g": predicted,
                    "signed_weight_error_g": residual,
                    "absolute_weight_error_g": abs(residual),
                }
            )
        residual_array = np.asarray(residuals, dtype=np.float64)
        metrics.append(
            {
                "candidate_id": candidate_id,
                "family": family,
                "family_label": FAMILY_LABELS[family],
                "mean_signed_error_g": float(np.mean(residual_array)),
                "mean_huber_loss": huber_loss(residual_array, HUBER_DELTA_G),
                "huber_delta_g": HUBER_DELTA_G,
                "berry_count": len(berry_ids),
            }
        )

    family_counts = Counter(row["family"] for row in metrics)
    expected_counts = Counter(row["family"] for row in registry)
    if family_counts != expected_counts:
        raise RuntimeError(f"Family counts changed: {family_counts} != {expected_counts}")
    if len(predictions) != 1591 * 14:
        raise RuntimeError(f"Expected {1591 * 14:,} predictions, found {len(predictions):,}")
    metrics.sort(key=lambda row: (row["family"], row["candidate_id"]))
    predictions.sort(key=lambda row: (row["candidate_id"], row["physical_berry_id"]))
    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "candidate_performance_metrics_ls001_ls014.csv"
    predictions_path = output_root / "berry_weight_predictions_ls001_ls014.csv"
    graph_path = output_root / "candidate_performance_map_ls001_ls014.png"
    write_csv(metrics_path, metrics)
    write_csv(predictions_path, predictions)
    plot_candidate_map(metrics, graph_path, berry_count=14)
    best = min(metrics, key=lambda row: (row["mean_huber_loss"], row["candidate_id"]))
    summary = {
        "evaluation_role": "held_out_development_set_no_candidate_refitting",
        "candidate_count": len(metrics),
        "berry_count": len(berry_ids),
        "candidate_berry_prediction_count": len(predictions),
        "huber_delta_g": HUBER_DELTA_G,
        "family_counts": dict(family_counts),
        "best_candidate_by_dev_huber": best,
        "uniform_manual_track_confidence_note": (
            "Label Studio boxes contain no detector confidence; all observations use "
            "confidence 1.0, so confidence-weighted mean equals arithmetic mean."
        ),
        "candidate_registry": str(registry_path),
        "metrics_csv": str(metrics_path),
        "predictions_csv": str(predictions_path),
        "graph": str(graph_path),
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT / "evaluation",
    )
    parser.add_argument("--calibration-root", type=Path, default=DEFAULT_CALIBRATION_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
