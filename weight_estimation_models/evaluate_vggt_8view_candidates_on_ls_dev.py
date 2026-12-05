"""Evaluate the frozen eight-view VGGT candidate families on LS dev berries.

This script does not fit or tune on the dev set. It applies the calibration
equations learned from the original 11 berries and the exact density draws in
the revised 1,591-candidate registry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_8view_vggt_nov17/candidate_registry.csv"
)
DEFAULT_FIT_ROOT = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_8view_vggt_nov17/vggt_8view_fits"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov9/inputs/ls_weight_dev_measurements_ls001_ls010.csv"
)

FAMILY_NATIVE_COLUMNS = {
    "vggt_convex_hull_zero_intercept": "convex_hull_native_volume",
    "vggt_convex_hull_affine": "convex_hull_native_volume",
    "vggt_voxel096_zero_intercept": "voxel_096_native_volume",
    "vggt_voxel096_affine": "voxel_096_native_volume",
    "vggt_voxel128_zero_intercept": "voxel_128_native_volume",
    "vggt_voxel128_affine": "voxel_128_native_volume",
    "vggt_voxel160_zero_intercept": "voxel_160_native_volume",
    "vggt_voxel160_affine": "voxel_160_native_volume",
    "vggt_voxel160_quadratic": "voxel_160_native_volume",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def apply_calibration(model: dict[str, Any], native_volume: float) -> float:
    coefficients = model["coefficients"]
    calibration = model["calibration_model"]
    if calibration in {"zero_intercept", "affine"}:
        return (
            float(coefficients["slope"]) * native_volume
            + float(coefficients["intercept_ml"])
        )
    if calibration == "quadratic":
        return (
            float(coefficients["a"]) * native_volume**2
            + float(coefficients["b"]) * native_volume
            + float(coefficients["c"])
        )
    raise ValueError(f"Unsupported calibration model: {calibration}")


def huber_loss(error: float, delta: float) -> float:
    absolute = abs(error)
    if absolute <= delta:
        return 0.5 * error**2
    return delta * (absolute - 0.5 * delta)


def run(args: argparse.Namespace) -> dict[str, Any]:
    berry_ids = list(dict.fromkeys(args.berry_ids))
    if not berry_ids:
        raise ValueError("At least one berry ID is required")

    registry = read_csv(Path(args.registry).resolve())
    candidates = [row for row in registry if row["family"] in FAMILY_NATIVE_COLUMNS]
    if len(candidates) != 90:
        raise RuntimeError(f"Expected 90 VGGT candidates, found {len(candidates)}")

    measurements = {
        row["physical_berry_id"]: float(row["recorded_weight_g"])
        for row in read_csv(Path(args.measurements_csv).resolve())
        if row["physical_berry_id"] in berry_ids
    }
    if set(measurements) != set(berry_ids):
        missing = sorted(set(berry_ids) - set(measurements))
        raise RuntimeError(f"Missing measured weights for: {missing}")

    surface_rows = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.surface_csv).resolve())
        if row["physical_berry_id"] in berry_ids
    }
    repair_rows = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.repair_csv).resolve())
        if row["physical_berry_id"] in berry_ids
    }
    if set(surface_rows) != set(berry_ids) or set(repair_rows) != set(berry_ids):
        raise RuntimeError("Surface or voxel-repair results do not cover every requested berry")

    native_by_berry: dict[str, dict[str, float]] = {}
    for berry_id in berry_ids:
        source = {**surface_rows[berry_id], **repair_rows[berry_id]}
        native_by_berry[berry_id] = {}
        for native_column in set(FAMILY_NATIVE_COLUMNS.values()):
            value = source.get(native_column, "")
            if value == "" or not math.isfinite(float(value)):
                raise RuntimeError(f"Invalid {native_column} for {berry_id}: {value!r}")
            native_by_berry[berry_id][native_column] = float(value)

    fit_root = Path(args.fit_root).resolve()
    models = {
        family: json.loads((fit_root / f"{family}.json").read_text(encoding="utf-8"))
        for family in FAMILY_NATIVE_COLUMNS
    }

    prediction_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        family = candidate["family"]
        density = float(candidate["density_g_per_ml"])
        model = models[family]
        native_column = FAMILY_NATIVE_COLUMNS[family]
        candidate_predictions: list[dict[str, Any]] = []
        for berry_id in berry_ids:
            native_volume = native_by_berry[berry_id][native_column]
            predicted_volume = apply_calibration(model, native_volume)
            predicted_weight = predicted_volume * density
            actual_weight = measurements[berry_id]
            error = predicted_weight - actual_weight
            row = {
                "candidate_id": candidate_id,
                "family": family,
                "physical_berry_id": berry_id,
                "recorded_weight_g": actual_weight,
                "native_volume_column": native_column,
                "native_volume_units_cubed": native_volume,
                "calibration_model": model["calibration_model"],
                "predicted_volume_ml": predicted_volume,
                "density_g_per_ml": density,
                "predicted_weight_g": predicted_weight,
                "signed_weight_error_g": error,
                "absolute_weight_error_g": abs(error),
                "huber_loss_delta_5g": huber_loss(error, args.huber_delta_g),
            }
            prediction_rows.append(row)
            candidate_predictions.append(row)

        errors = [float(row["signed_weight_error_g"]) for row in candidate_predictions]
        huber = [float(row["huber_loss_delta_5g"]) for row in candidate_predictions]
        metrics_rows.append(
            {
                "candidate_id": candidate_id,
                "family": family,
                "berry_count": len(candidate_predictions),
                "mean_signed_error_g": sum(errors) / len(errors),
                "mean_absolute_error_g": sum(abs(value) for value in errors) / len(errors),
                "mean_huber_loss_delta_5g": sum(huber) / len(huber),
                "rmse_g": math.sqrt(sum(value**2 for value in errors) / len(errors)),
            }
        )

    output_root = Path(args.output_root).resolve()
    write_csv(output_root / "berry_weight_predictions.csv", prediction_rows)
    write_csv(output_root / "candidate_performance_metrics.csv", metrics_rows)
    summary = {
        "evaluation_status": "holdout_dev_partial_batch_no_refitting",
        "berry_ids": berry_ids,
        "berry_count": len(berry_ids),
        "candidate_count": len(metrics_rows),
        "family_count": len(FAMILY_NATIVE_COLUMNS),
        "prediction_count": len(prediction_rows),
        "huber_delta_g": args.huber_delta_g,
        "best_candidate_by_mean_huber_loss": min(
            metrics_rows, key=lambda row: float(row["mean_huber_loss_delta_5g"])
        ),
    }
    write_json(output_root / "evaluation_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    parser.add_argument("--fit-root", default=DEFAULT_FIT_ROOT)
    parser.add_argument("--measurements-csv", default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--surface-csv", required=True)
    parser.add_argument("--repair-csv", required=True)
    parser.add_argument("--berry-ids", nargs="+", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--huber-delta-g", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps(result, indent=2, sort_keys=True))
