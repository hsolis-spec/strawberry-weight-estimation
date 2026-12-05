"""Fit one global native-geometry-to-milliliter scale from measured berries.

This is calibration, not validation. The fitted results are explicitly labeled
in-sample until a separate holdout collection is available.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    utc_now,
    write_csv,
    write_json,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_measurements(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in read_csv(path):
        berry_id = row["physical_berry_id"]
        raw = row.get("recorded_volume_ml", "")
        if raw and berry_id not in values:
            values[berry_id] = float(raw)
    return values


def run(args: argparse.Namespace) -> dict[str, Any]:
    summary_path = Path(args.volume_summary).resolve()
    measurements = load_measurements(Path(args.measurements_csv).resolve())
    rows = read_csv(summary_path)
    native_by_berry: dict[str, float] = {}
    for row in rows:
        berry_id = row["physical_berry_id"]
        native_raw = row.get(args.native_volume_column, "")
        if native_raw:
            native = float(native_raw)
            if np.isfinite(native) and native > 0:
                native_by_berry[berry_id] = native
    pairs = [
        (berry_id, native, measurements[berry_id])
        for berry_id, native in sorted(native_by_berry.items())
        if berry_id in measurements
    ]
    if len(pairs) < 2:
        raise ValueError("Need at least two valid native-volume/measurement pairs")
    x = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    y = np.asarray([pair[2] for pair in pairs], dtype=np.float64)
    fit_intercept = bool(getattr(args, "fit_intercept", False))
    if fit_intercept:
        design = np.column_stack((x, np.ones_like(x)))
        volume_multiplier, volume_intercept_ml = np.linalg.lstsq(
            design, y, rcond=None
        )[0]
        volume_multiplier = float(volume_multiplier)
        volume_intercept_ml = float(volume_intercept_ml)
        calibration_model = "affine_least_squares"
    else:
        volume_multiplier = float(np.dot(x, y) / np.dot(x, x))
        volume_intercept_ml = 0.0
        calibration_model = "zero_intercept_least_squares"
    linear_scale_to_cm = (
        float(np.cbrt(volume_multiplier)) if volume_multiplier > 0 else None
    )
    predictions = x * volume_multiplier + volume_intercept_ml
    errors = predictions - y
    mse = float(np.mean(errors**2))
    mae = float(np.mean(np.abs(errors)))
    denominator = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(errors**2)) / denominator if denominator else None
    prediction_rows = []
    for berry_id, native in sorted(native_by_berry.items()):
        measured = measurements.get(berry_id)
        predicted = native * volume_multiplier + volume_intercept_ml
        prediction_rows.append({
            "physical_berry_id": berry_id,
            "native_volume_units_cubed": native,
            "recorded_volume_ml": "" if measured is None else measured,
            "fitted_volume_ml": predicted,
            "signed_error_ml": "" if measured is None else predicted - measured,
            "absolute_error_ml": "" if measured is None else abs(predicted - measured),
        })
    output = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "evaluation_status": "in_sample_calibration_only",
        "calibration_model": calibration_model,
        "source_volume_summary": str(summary_path),
        "native_volume_column": args.native_volume_column,
        "berry_count": len(pairs),
        "prediction_berry_count": len(prediction_rows),
        "volume_multiplier_ml_per_native_unit_cubed": volume_multiplier,
        "volume_intercept_ml": volume_intercept_ml,
        "equivalent_linear_scale_to_cm": linear_scale_to_cm,
        "mse_ml2": mse,
        "mae_ml": mae,
        "r2_in_sample": r2,
        "predictions": prediction_rows,
    }
    output_path = Path(args.output_json).resolve()
    write_json(output_path, output)
    write_csv(output_path.with_suffix(".csv"), prediction_rows)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume-summary", required=True)
    parser.add_argument("--measurements-csv", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--native-volume-column", default="poisson_native_volume")
    parser.add_argument(
        "--fit-intercept",
        action="store_true",
        help="Fit volume_ml = multiplier * native_volume + intercept_ml",
    )
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(f"linear_scale_to_cm={result['equivalent_linear_scale_to_cm']:.8f}")
