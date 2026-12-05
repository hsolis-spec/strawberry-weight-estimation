"""Calibrate slice integration with paired alpha and depth-scale samples.

This experiment reuses the cached per-frame geometry from the October Depth
Pro run. A global multiplier applied to every metric depth scales all three
reconstructed dimensions equally, so each cached volume coefficient scales by
``depth_multiplier ** 3``. Density and weight are deliberately excluded: the
ranking target is measured berry volume only.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.deterministic_slice_integration import (  # noqa: E402
    aggregate_values,
)


DEFAULT_SOURCE_ROOT = (
    PROJECT_ROOT / "reports/deterministic_slice_calibration_oct21_full_recompute"
)
DEFAULT_GEOMETRY_CSV = DEFAULT_SOURCE_ROOT / "per_observation_geometry_variants.csv"
DEFAULT_MEASUREMENTS_CSV = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/deterministic_slice_depth_scale_calibration_oct27"

SLICE_WIDTHS = (1.0, 2.0, 3.0)
DEPTH_STATISTICS = ("mean", "median", "percentile_05", "percentile_95")
TRACK_AGGREGATIONS = ("mean", "median", "confidence_weighted_mean")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_parameter_pairs(
    count: int,
    seed: int,
    alpha_min: float,
    alpha_max: float,
    depth_multiplier_min: float,
    depth_multiplier_max: float,
) -> list[dict[str, float | int]]:
    if count <= 0:
        raise ValueError("count must be greater than zero")
    if not 0 < alpha_min < alpha_max:
        raise ValueError("alpha bounds must satisfy 0 < minimum < maximum")
    if not 0 < depth_multiplier_min < depth_multiplier_max:
        raise ValueError(
            "depth multiplier bounds must satisfy 0 < minimum < maximum"
        )

    rng = np.random.default_rng(seed)
    alphas = rng.uniform(alpha_min, alpha_max, count)
    depth_multipliers = rng.uniform(
        depth_multiplier_min, depth_multiplier_max, count
    )
    return [
        {
            "parameter_pair_id": index,
            "hidden_thickness_ratio_alpha": float(alpha),
            "depth_multiplier": float(depth_multiplier),
        }
        for index, (alpha, depth_multiplier) in enumerate(
            zip(alphas, depth_multipliers), start=1
        )
    ]


def scaled_volume(
    unit_alpha_volume_cm3: float,
    alpha: float,
    depth_multiplier: float,
) -> float:
    """Apply alpha and a uniform metric-depth correction to a cached volume."""

    return unit_alpha_volume_cm3 * alpha * depth_multiplier**3


def volume_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    errors = predicted - observed
    absolute = np.abs(errors)
    squared = np.square(errors)
    return {
        "volume_ml_mse": float(np.mean(squared)),
        "volume_ml_rmse": float(np.sqrt(np.mean(squared))),
        "volume_ml_mae": float(np.mean(absolute)),
        "volume_ml_bias": float(np.mean(errors)),
        "volume_ml_max_absolute_error": float(np.max(absolute)),
    }


def aggregate_geometry(
    geometry_rows: list[dict[str, str]],
    slice_widths: tuple[float, ...] = SLICE_WIDTHS,
    depth_statistics: tuple[str, ...] = DEPTH_STATISTICS,
    track_aggregations: tuple[str, ...] = TRACK_AGGREGATIONS,
) -> tuple[
    dict[tuple[float, str, str], dict[str, float]],
    dict[tuple[float, str, str], dict[str, int]],
]:
    usable = [
        row
        for row in geometry_rows
        if row.get("slice_integration_status") == "ok"
        and row.get("unit_alpha_volume_cm3")
    ]
    coefficients_by_variant: dict[tuple[float, str, str], dict[str, float]] = {}
    counts_by_variant: dict[tuple[float, str, str], dict[str, int]] = {}

    for slice_width in slice_widths:
        for depth_statistic in depth_statistics:
            matching = [
                row
                for row in usable
                if math.isclose(float(row["slice_width_px"]), slice_width)
                and row["depth_statistic"] == depth_statistic
            ]
            by_berry: dict[str, list[dict[str, str]]] = {}
            for row in matching:
                by_berry.setdefault(row["physical_berry_id"], []).append(row)

            for aggregation in track_aggregations:
                variant = (slice_width, depth_statistic, aggregation)
                coefficients: dict[str, float] = {}
                counts: dict[str, int] = {}
                for berry_id, rows in by_berry.items():
                    values = [float(row["unit_alpha_volume_cm3"]) for row in rows]
                    confidences = [float(row["confidence"]) for row in rows]
                    coefficients[berry_id] = aggregate_values(
                        values, aggregation, confidences
                    )
                    counts[berry_id] = len(rows)
                coefficients_by_variant[variant] = coefficients
                counts_by_variant[variant] = counts

    return coefficients_by_variant, counts_by_variant


def run_experiment(
    geometry_csv: Path,
    measurements_csv: Path,
    output_root: Path,
    pairs: list[dict[str, float | int]],
    slice_widths: tuple[float, ...] = SLICE_WIDTHS,
    depth_statistics: tuple[str, ...] = DEPTH_STATISTICS,
    track_aggregations: tuple[str, ...] = TRACK_AGGREGATIONS,
) -> dict[str, Any]:
    geometry_rows = read_csv(geometry_csv)
    mask_methods = {row.get("mask_method", "") for row in geometry_rows}
    mask_methods.discard("")
    if len(mask_methods) > 1:
        raise RuntimeError(f"Geometry CSV mixes mask methods: {sorted(mask_methods)}")
    mask_method = next(iter(mask_methods), "historical_unspecified")
    measurement_rows = read_csv(measurements_csv)
    measurements = {
        row["physical_berry_id"]: (
            None
            if not row.get("recorded_volume_ml")
            else float(row["recorded_volume_ml"])
        )
        for row in measurement_rows
    }
    measured_ids = sorted(
        berry_id for berry_id, volume in measurements.items() if volume is not None
    )
    if len(measured_ids) != 10:
        raise RuntimeError(
            f"Expected 10 measured-volume berries, found {len(measured_ids)}"
        )

    coefficients_by_variant, counts_by_variant = aggregate_geometry(
        geometry_rows,
        slice_widths,
        depth_statistics,
        track_aggregations,
    )
    expected_variant_count = (
        len(slice_widths) * len(depth_statistics) * len(track_aggregations)
    )
    if len(coefficients_by_variant) != expected_variant_count:
        raise RuntimeError(
            f"Expected {expected_variant_count} structural variants, "
            f"found {len(coefficients_by_variant)}"
        )

    candidate_rows: list[dict[str, Any]] = []
    candidate_prediction_rows: list[dict[str, Any]] = []
    for variant, coefficients in coefficients_by_variant.items():
        slice_width, depth_statistic, aggregation = variant
        missing = sorted(set(measured_ids) - set(coefficients))
        if missing:
            raise RuntimeError(f"Missing measured berries for {variant}: {missing}")
        base_coefficients = np.asarray(
            [coefficients[berry_id] for berry_id in measured_ids], dtype=np.float64
        )
        truth = np.asarray(
            [float(measurements[berry_id]) for berry_id in measured_ids],
            dtype=np.float64,
        )
        counts = counts_by_variant[variant]
        for pair in pairs:
            alpha = float(pair["hidden_thickness_ratio_alpha"])
            depth_multiplier = float(pair["depth_multiplier"])
            predicted = base_coefficients * alpha * depth_multiplier**3
            candidate_id = (
                f"sw{int(slice_width)}_{depth_statistic}_{aggregation}_"
                f"pair{int(pair['parameter_pair_id']):03d}"
            )
            candidate_rows.append(
                {
                    "candidate_id": candidate_id,
                    "slice_width_px": slice_width,
                    "depth_statistic": depth_statistic,
                    "track_aggregation": aggregation,
                    **pair,
                    "volume_berry_count": len(measured_ids),
                    "minimum_observations_per_berry": min(
                        counts[berry_id] for berry_id in measured_ids
                    ),
                    **volume_metrics(predicted, truth),
                }
            )
            for berry_id in sorted(measurements):
                if berry_id not in coefficients:
                    continue
                measured = measurements[berry_id]
                berry_prediction = scaled_volume(
                    coefficients[berry_id], alpha, depth_multiplier
                )
                candidate_prediction_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "slice_width_px": slice_width,
                        "depth_statistic": depth_statistic,
                        "track_aggregation": aggregation,
                        **pair,
                        "physical_berry_id": berry_id,
                        "measured_volume_ml": "" if measured is None else measured,
                        "predicted_volume_ml": berry_prediction,
                        "volume_error_ml": (
                            "" if measured is None else berry_prediction - measured
                        ),
                        "unit_alpha_depth1_volume_cm3": coefficients[berry_id],
                        "observation_count": counts[berry_id],
                    }
                )

    ranked = sorted(
        candidate_rows,
        key=lambda row: (float(row["volume_ml_mse"]), str(row["candidate_id"])),
    )
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    best = ranked[0]
    best_variant = (
        float(best["slice_width_px"]),
        str(best["depth_statistic"]),
        str(best["track_aggregation"]),
    )
    best_coefficients = coefficients_by_variant[best_variant]
    best_predictions: list[dict[str, Any]] = []
    for berry_id in sorted(measurements):
        if berry_id not in best_coefficients:
            continue
        predicted = scaled_volume(
            best_coefficients[berry_id],
            float(best["hidden_thickness_ratio_alpha"]),
            float(best["depth_multiplier"]),
        )
        measured = measurements[berry_id]
        best_predictions.append(
            {
                "physical_berry_id": berry_id,
                "measured_volume_ml": "" if measured is None else measured,
                "predicted_volume_ml": predicted,
                "volume_error_ml": "" if measured is None else predicted - measured,
                "unit_alpha_depth1_volume_cm3": best_coefficients[berry_id],
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "random_alpha_depth_multiplier_pairs.csv", pairs)
    write_csv(output_root / "candidate_volume_metrics_ranked.csv", ranked)
    write_csv(
        output_root / "all_candidate_per_berry_predictions.csv",
        candidate_prediction_rows,
    )
    write_csv(output_root / "best_candidate_per_berry.csv", best_predictions)

    best_config = {
        "schema_version": 1,
        "mask_method": mask_method,
        "slice_axis": "principal_major_axis",
        "slice_width_px": best["slice_width_px"],
        "depth_statistic": best["depth_statistic"],
        "track_aggregation": best["track_aggregation"],
        "hidden_thickness_ratio_alpha": best["hidden_thickness_ratio_alpha"],
        "depth_multiplier": best["depth_multiplier"],
        "density_used": False,
        "ranking_metric": "volume_ml_mse",
        "calibration_scope": "in_sample_oct2026_10_measured_volumes",
    }
    (output_root / "best_calibrated_config.json").write_text(
        json.dumps(best_config, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "candidate_count": len(ranked),
        "candidate_prediction_count": len(candidate_prediction_rows),
        "structural_configuration_count": expected_variant_count,
        "parameter_pair_count_per_structure": len(pairs),
        "measured_volume_berry_count": len(measured_ids),
        "best_candidate": best,
        "best_config": best_config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry-csv", type=Path, default=DEFAULT_GEOMETRY_CSV)
    parser.add_argument("--measurements-csv", type=Path, default=DEFAULT_MEASUREMENTS_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=20261027)
    parser.add_argument("--parameter-pairs", type=int, default=100)
    parser.add_argument("--alpha-min", type=float, default=0.5)
    parser.add_argument("--alpha-max", type=float, default=1.5)
    parser.add_argument("--depth-multiplier-min", type=float, default=1.0)
    parser.add_argument("--depth-multiplier-max", type=float, default=2.5)
    parser.add_argument("--slice-width-px", type=float, action="append")
    parser.add_argument(
        "--depth-statistic", action="append", choices=DEPTH_STATISTICS
    )
    parser.add_argument(
        "--track-aggregation", action="append", choices=TRACK_AGGREGATIONS
    )
    args = parser.parse_args()
    selected_slice_widths = tuple(dict.fromkeys(args.slice_width_px or SLICE_WIDTHS))
    selected_depth_statistics = tuple(
        dict.fromkeys(args.depth_statistic or DEPTH_STATISTICS)
    )
    selected_track_aggregations = tuple(
        dict.fromkeys(args.track_aggregation or TRACK_AGGREGATIONS)
    )

    pairs = sample_parameter_pairs(
        count=args.parameter_pairs,
        seed=args.seed,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        depth_multiplier_min=args.depth_multiplier_min,
        depth_multiplier_max=args.depth_multiplier_max,
    )
    results = run_experiment(
        geometry_csv=args.geometry_csv.resolve(),
        measurements_csv=args.measurements_csv.resolve(),
        output_root=args.output_root.resolve(),
        pairs=pairs,
        slice_widths=selected_slice_widths,
        depth_statistics=selected_depth_statistics,
        track_aggregations=selected_track_aggregations,
    )
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_status": "in_sample_calibration_not_generalization_evaluation",
        "geometry_source": str(args.geometry_csv.resolve()),
        "measurements_source": str(args.measurements_csv.resolve()),
        "slice_widths_px": list(selected_slice_widths),
        "depth_statistics": list(selected_depth_statistics),
        "track_aggregations": list(selected_track_aggregations),
        "alpha_distribution": {
            "type": "uniform",
            "minimum": args.alpha_min,
            "maximum": args.alpha_max,
        },
        "depth_multiplier_distribution": {
            "type": "uniform",
            "minimum": args.depth_multiplier_min,
            "maximum": args.depth_multiplier_max,
        },
        "random_seed": args.seed,
        "depth_scaling_rule": (
            "cached_unit_volume * alpha * depth_multiplier^3"
        ),
        "density_used": False,
        "loss": "mean squared volume error across 10 measured-volume berries",
        **results,
    }
    output_root = args.output_root.resolve()
    (output_root / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
