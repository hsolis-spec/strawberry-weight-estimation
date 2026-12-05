"""Compare calibrated volume reconstruction candidates without hiding failures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (
    SCHEMA_VERSION,
    utc_now,
    write_csv,
    write_json,
)


CANDIDATES = {
    "vggt": ("vggt/surfaces/volume_summary.csv", "poisson_native_volume"),
    "mast3r_slam": (
        "mast3r_slam/surfaces/volume_summary.csv",
        "poisson_native_volume",
    ),
    "sam3d_objects": (
        "sam3d_objects/volume_summary.csv",
        "sam_native_volume_median",
    ),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def optional_positive_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def load_truth(path: Path) -> tuple[list[str], dict[str, float]]:
    ordered: list[str] = []
    volumes: dict[str, float] = {}
    for row in read_csv(path):
        berry_id = row["physical_berry_id"]
        if berry_id not in ordered:
            ordered.append(berry_id)
        value = optional_positive_float(row.get("recorded_volume_ml"))
        if value is not None and berry_id not in volumes:
            volumes[berry_id] = value
    if not ordered:
        raise ValueError(f"No physical berries found in {path}")
    return ordered, volumes


def evaluate_candidate(
    model: str,
    rows: list[dict[str, str]],
    native_column: str,
    expected_ids: list[str],
    truth: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_id: dict[str, dict[str, str]] = {}
    duplicates: set[str] = set()
    for row in rows:
        berry_id = row["physical_berry_id"]
        if berry_id in by_id:
            duplicates.add(berry_id)
        by_id[berry_id] = row
    if duplicates:
        raise ValueError(f"{model}: duplicate berry rows: {sorted(duplicates)}")

    native_by_id = {
        berry_id: optional_positive_float(row.get(native_column))
        for berry_id, row in by_id.items()
    }
    pairs = [
        (berry_id, native_by_id.get(berry_id), truth[berry_id])
        for berry_id in expected_ids
        if berry_id in truth and native_by_id.get(berry_id) is not None
    ]
    multiplier: float | None = None
    linear_scale: float | None = None
    if len(pairs) >= 2:
        x = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
        y = np.asarray([pair[2] for pair in pairs], dtype=np.float64)
        multiplier = float(np.dot(x, y) / np.dot(x, x))
        linear_scale = float(np.cbrt(multiplier))

    details: list[dict[str, Any]] = []
    evaluated_errors: list[float] = []
    measured_values: list[float] = []
    for berry_id in expected_ids:
        source = by_id.get(berry_id, {})
        native = native_by_id.get(berry_id)
        measured = truth.get(berry_id)
        if not source:
            status = "missing_reconstruction"
        elif native is None:
            status = "invalid_native_volume"
        elif measured is None:
            status = "no_ground_truth_volume"
        elif multiplier is None:
            status = "insufficient_calibration_pairs"
        else:
            status = "evaluated_in_sample"
        predicted = native * multiplier if native is not None and multiplier is not None else None
        signed_error = predicted - measured if predicted is not None and measured is not None else None
        if status == "evaluated_in_sample" and signed_error is not None:
            evaluated_errors.append(signed_error)
            measured_values.append(measured)
        details.append(
            {
                "model": model,
                "physical_berry_id": berry_id,
                "status": status,
                "recorded_volume_ml": measured,
                "native_volume_units_cubed": native,
                "fitted_volume_ml": predicted,
                "signed_error_ml": signed_error,
                "absolute_error_ml": abs(signed_error) if signed_error is not None else None,
                "sam_view_count": source.get("view_count", ""),
                "sam_valid_watertight_view_count": source.get(
                    "valid_watertight_view_count", ""
                ),
                "sam_native_volume_coefficient_of_variation": source.get(
                    "sam_native_volume_coefficient_of_variation", ""
                ),
            }
        )

    errors = np.asarray(evaluated_errors, dtype=np.float64)
    measured_array = np.asarray(measured_values, dtype=np.float64)
    mse = float(np.mean(errors**2)) if len(errors) else None
    denominator = (
        float(np.sum((measured_array - measured_array.mean()) ** 2))
        if len(measured_array)
        else 0.0
    )
    r2 = 1.0 - float(np.sum(errors**2)) / denominator if denominator > 0 else None
    valid_native_count = sum(native_by_id.get(berry_id) is not None for berry_id in expected_ids)
    measured_count = len(truth)
    evaluated_count = len(errors)
    metrics = {
        "model": model,
        "evaluation_status": "in_sample_calibration_only",
        "expected_physical_berry_count": len(expected_ids),
        "ground_truth_volume_count": measured_count,
        "reconstruction_row_count": sum(berry_id in by_id for berry_id in expected_ids),
        "valid_native_volume_count": valid_native_count,
        "valid_native_volume_rate": valid_native_count / len(expected_ids),
        "evaluated_volume_count": evaluated_count,
        "measured_volume_coverage_rate": evaluated_count / measured_count if measured_count else 0.0,
        "eligible_for_primary_ranking": evaluated_count == measured_count,
        "volume_multiplier_ml_per_native_unit_cubed": multiplier,
        "equivalent_linear_scale_to_cm": linear_scale,
        "mse_ml2": mse,
        "rmse_ml": math.sqrt(mse) if mse is not None else None,
        "mae_ml": float(np.mean(np.abs(errors))) if len(errors) else None,
        "mean_signed_error_ml": float(np.mean(errors)) if len(errors) else None,
        "r2_in_sample": r2,
        "missing_or_invalid_berry_count": len(expected_ids) - valid_native_count,
    }
    return metrics, details


def compare(
    results_root: Path,
    measurements_csv: Path,
    output_root: Path,
) -> dict[str, Any]:
    expected_ids, truth = load_truth(measurements_csv)
    all_metrics: list[dict[str, Any]] = []
    all_details: list[dict[str, Any]] = []
    missing_inputs: list[str] = []
    for model, (relative_path, native_column) in CANDIDATES.items():
        summary_path = results_root / relative_path
        if summary_path.exists():
            rows = read_csv(summary_path)
        else:
            rows = []
            missing_inputs.append(str(summary_path))
        metrics, details = evaluate_candidate(
            model, rows, native_column, expected_ids, truth
        )
        metrics["source_volume_summary"] = str(summary_path)
        all_metrics.append(metrics)
        all_details.extend(details)

    ranking = [
        row for row in all_metrics
        if row["eligible_for_primary_ranking"] and row["mse_ml2"] is not None
    ]
    ranking.sort(key=lambda row: (row["mse_ml2"], row["mae_ml"]))
    output = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "evaluation_status": "in_sample_calibration_only",
        "results_root": str(results_root),
        "measurements_csv": str(measurements_csv),
        "expected_physical_berry_count": len(expected_ids),
        "ground_truth_volume_count": len(truth),
        "missing_input_files": missing_inputs,
        "primary_ranking": [row["model"] for row in ranking],
        "ranking_rule": (
            "Only candidates covering every measured-volume berry are ranked; "
            "eligible candidates are ordered by MSE then MAE."
        ),
        "candidate_metrics": all_metrics,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "comparison.json", output)
    write_csv(output_root / "candidate_metrics.csv", all_metrics)
    write_csv(output_root / "per_berry_predictions.csv", all_details)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("reports/3d_reconstruction_oct23/results"),
    )
    parser.add_argument(
        "--measurements-csv",
        type=Path,
        default=Path(
            "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/"
            "recorded_weight_volume_matches/physical_berry_measurements.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reports/3d_reconstruction_oct23/comparison"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = compare(
        args.results_root.resolve(),
        args.measurements_csv.resolve(),
        args.output_root.resolve(),
    )
    print(json.dumps(result, indent=2))
