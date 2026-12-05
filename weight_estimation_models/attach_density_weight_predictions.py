"""Attach fixed-density weight estimates and in-sample error summaries to volumes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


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


def metrics(errors: list[float], prefix: str) -> dict[str, float | int]:
    values = np.asarray(errors, dtype=np.float64)
    if not values.size:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_mae": float("nan"),
            f"{prefix}_rmse": float("nan"),
            f"{prefix}_bias": float("nan"),
        }
    return {
        f"{prefix}_count": int(values.size),
        f"{prefix}_mae": float(np.mean(np.abs(values))),
        f"{prefix}_rmse": float(np.sqrt(np.mean(values**2))),
        f"{prefix}_bias": float(np.mean(values)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    prediction_path = Path(args.volume_predictions).resolve()
    measurement_path = Path(args.measurements_csv).resolve()
    output_path = Path(args.output_csv).resolve()
    if args.density_g_per_ml <= 0:
        raise ValueError("density must be greater than zero")

    measurements = {
        row["physical_berry_id"]: row for row in read_csv(measurement_path)
    }
    output_rows: list[dict[str, Any]] = []
    volume_errors: list[float] = []
    weight_errors: list[float] = []
    for source in read_csv(prediction_path):
        berry_id = source["physical_berry_id"]
        raw_volume = str(source.get(args.predicted_volume_column, "")).strip()
        if not raw_volume:
            continue
        predicted_volume = float(raw_volume)
        measured = measurements.get(berry_id, {})
        measured_volume_raw = str(measured.get("recorded_volume_ml", "")).strip()
        measured_weight_raw = str(measured.get("recorded_weight_g", "")).strip()
        measured_volume = float(measured_volume_raw) if measured_volume_raw else None
        measured_weight = float(measured_weight_raw) if measured_weight_raw else None
        predicted_weight = predicted_volume * args.density_g_per_ml
        volume_error = None if measured_volume is None else predicted_volume - measured_volume
        weight_error = None if measured_weight is None else predicted_weight - measured_weight
        if volume_error is not None:
            volume_errors.append(volume_error)
        if weight_error is not None:
            weight_errors.append(weight_error)
        output_rows.append(
            {
                "pipeline": args.pipeline,
                "physical_berry_id": berry_id,
                "recorded_volume_ml": "" if measured_volume is None else measured_volume,
                "predicted_volume_ml": predicted_volume,
                "volume_signed_error_ml": "" if volume_error is None else volume_error,
                "volume_absolute_error_ml": (
                    "" if volume_error is None else abs(volume_error)
                ),
                "fixed_density_g_per_ml": args.density_g_per_ml,
                "recorded_weight_g": "" if measured_weight is None else measured_weight,
                "predicted_weight_g": predicted_weight,
                "weight_signed_error_g": "" if weight_error is None else weight_error,
                "weight_absolute_error_g": "" if weight_error is None else abs(weight_error),
            }
        )
    if not output_rows:
        raise ValueError(f"No usable volume predictions in {prediction_path}")
    write_csv(output_path, output_rows)
    summary = {
        "pipeline": args.pipeline,
        "evaluation_status": "in_sample_calibration_only",
        "volume_prediction_source": str(prediction_path),
        "measurement_source": str(measurement_path),
        "fixed_density_g_per_ml": args.density_g_per_ml,
        "prediction_count": len(output_rows),
        **metrics(volume_errors, "volume_ml"),
        **metrics(weight_errors, "weight_g"),
    }
    output_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume-predictions", required=True)
    parser.add_argument("--predicted-volume-column", required=True)
    parser.add_argument("--measurements-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--pipeline", required=True)
    parser.add_argument("--density-g-per-ml", type=float, default=0.9334)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
