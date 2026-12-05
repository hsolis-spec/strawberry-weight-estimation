"""Build the pruned, gram-output weight candidate registry.

This script does not select a winning weight model. It applies the approved
pruning and unit-conversion rules, then emits reproducible candidate metadata
and berry-level weight predictions for later comparison and visualization.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.run_deterministic_slice_depth_scale_experiment import (
    aggregate_geometry,
    read_csv,
    scaled_volume,
)


MEASUREMENTS_CSV = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)
COLOR_ALPHA_DENSITY_ROOT = (
    PROJECT_ROOT / "reports/deterministic_slice_calibration_oct21_full_recompute"
)
COLOR_DEPTH_SCALE_ROOT = (
    PROJECT_ROOT / "reports/deterministic_slice_depth_scale_calibration_oct27"
)
SAM2_DEPTH_SCALE_ROOT = (
    PROJECT_ROOT / "reports/deterministic_slice_sam2_volume_sweep_oct29/parameter_sweep"
)
ORIGINAL_VGGT_ROOT = PROJECT_ROOT / "reports/sam2_vggt_volume_calibrated_oct29/vggt"
REPAIRED_VGGT_ROOT = (
    PROJECT_ROOT / "reports/vggt_repair_sam3d_objects_nov2/vggt_repair"
)
FINAL_PROTOTYPE_ROOT = PROJECT_ROOT / "reports/final_weight_prototypes_nov5"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/pruned_weight_candidates_nov6"

HUBER_DELTA_ML = 5.0
DENSITY_MEAN = 0.9334
DENSITY_STD = 0.05
BASE_RANDOM_SEED = 20261106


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def huber_loss(residuals: np.ndarray, delta: float) -> float:
    absolute = np.abs(residuals)
    losses = np.where(
        absolute <= delta,
        0.5 * np.square(residuals),
        delta * (absolute - 0.5 * delta),
    )
    return float(np.mean(losses))


def sample_positive_densities(count: int, seed: int) -> np.ndarray:
    if count <= 0:
        raise ValueError("Density sample count must be positive")
    rng = np.random.default_rng(seed)
    values = rng.normal(DENSITY_MEAN, DENSITY_STD, count)
    while np.any(values <= 0):
        invalid = values <= 0
        values[invalid] = rng.normal(DENSITY_MEAN, DENSITY_STD, int(invalid.sum()))
    return values


def load_measurements() -> dict[str, dict[str, float | None]]:
    measurements: dict[str, dict[str, float | None]] = {}
    for row in read_csv(MEASUREMENTS_CSV):
        measurements[row["physical_berry_id"]] = {
            "weight_g": float(row["recorded_weight_g"]),
            "volume_ml": (
                None if not row.get("recorded_volume_ml") else float(row["recorded_volume_ml"])
            ),
        }
    if len(measurements) != 11:
        raise RuntimeError(f"Expected 11 measured berries, found {len(measurements)}")
    if sum(value["volume_ml"] is not None for value in measurements.values()) != 10:
        raise RuntimeError("Expected exactly 10 berries with recorded volume")
    return measurements


def prediction_row(
    candidate_id: str,
    category_number: int,
    physical_berry_id: str,
    predicted_weight_g: float,
    measurements: dict[str, dict[str, float | None]],
    predicted_volume_ml: float | None,
) -> dict[str, Any]:
    truth = measurements[physical_berry_id]
    measured_weight = float(truth["weight_g"])
    return {
        "candidate_id": candidate_id,
        "category_number": category_number,
        "physical_berry_id": physical_berry_id,
        "recorded_weight_g": measured_weight,
        "predicted_weight_g": float(predicted_weight_g),
        "signed_weight_error_g": float(predicted_weight_g - measured_weight),
        "absolute_weight_error_g": float(abs(predicted_weight_g - measured_weight)),
        "recorded_volume_ml": "" if truth["volume_ml"] is None else truth["volume_ml"],
        "predicted_volume_ml": "" if predicted_volume_ml is None else predicted_volume_ml,
    }


def registry_row(
    *,
    candidate_id: str,
    category_number: int,
    category_name: str,
    family: str,
    source_candidate_id: str,
    source_path: Path,
    density_g_per_ml: float | None,
    density_draw_index: int | None,
    conversion_rule: str,
    parameters: dict[str, Any],
    source_volume_huber_rank: int | None = None,
    source_volume_huber_loss: float | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "category_number": category_number,
        "category_name": category_name,
        "family": family,
        "source_candidate_id": source_candidate_id,
        "source_path": str(source_path.resolve()),
        "output_unit": "g",
        "density_g_per_ml": "" if density_g_per_ml is None else density_g_per_ml,
        "density_draw_index": "" if density_draw_index is None else density_draw_index,
        "conversion_rule": conversion_rule,
        "source_volume_huber_delta_ml": (
            "" if source_volume_huber_rank is None else HUBER_DELTA_ML
        ),
        "source_volume_huber_rank": (
            "" if source_volume_huber_rank is None else source_volume_huber_rank
        ),
        "source_volume_huber_loss": (
            "" if source_volume_huber_loss is None else source_volume_huber_loss
        ),
        "evaluation_status": "in_sample_calibration_only",
        "parameters_json": json.dumps(parameters, sort_keys=True, separators=(",", ":")),
    }


def geometry_coefficients(
    geometry_csv: Path,
) -> dict[tuple[float, str, str], dict[str, float]]:
    coefficients, _ = aggregate_geometry(read_csv(geometry_csv))
    return coefficients


def candidate_volume_predictions_from_geometry(
    candidate: dict[str, str],
    coefficients: dict[tuple[float, str, str], dict[str, float]],
    *,
    apply_depth_multiplier: bool,
) -> dict[str, float]:
    variant = (
        float(candidate["slice_width_px"]),
        candidate["depth_statistic"],
        candidate["track_aggregation"],
    )
    alpha = float(candidate["hidden_thickness_ratio_alpha"])
    depth_multiplier = float(candidate.get("depth_multiplier") or 1.0)
    return {
        berry_id: (
            scaled_volume(value, alpha, depth_multiplier)
            if apply_depth_multiplier
            else value * alpha
        )
        for berry_id, value in coefficients[variant].items()
    }


def volume_huber_ranking(
    candidates: list[dict[str, str]],
    prediction_lookup: dict[str, dict[str, float]],
    measurements: dict[str, dict[str, float | None]],
) -> list[dict[str, Any]]:
    measured_ids = [
        berry_id
        for berry_id, truth in measurements.items()
        if truth["volume_ml"] is not None
    ]
    scored: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        predictions = prediction_lookup[candidate_id]
        residuals = np.asarray(
            [
                predictions[berry_id] - float(measurements[berry_id]["volume_ml"])
                for berry_id in measured_ids
            ],
            dtype=np.float64,
        )
        scored.append(
            {
                **candidate,
                "volume_huber_delta_ml": HUBER_DELTA_ML,
                "volume_huber_loss": huber_loss(residuals, HUBER_DELTA_ML),
            }
        )
    scored.sort(key=lambda row: (float(row["volume_huber_loss"]), row["candidate_id"]))
    for rank, row in enumerate(scored, start=1):
        row["volume_huber_rank"] = rank
    return scored


def add_existing_alpha_density_candidates(
    registry: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    measurements: dict[str, dict[str, float | None]],
) -> None:
    source = COLOR_ALPHA_DENSITY_ROOT / "candidate_metrics_ranked.csv"
    coefficients = geometry_coefficients(
        COLOR_ALPHA_DENSITY_ROOT / "per_observation_geometry_variants.csv"
    )
    rows = read_csv(source)
    if len(rows) != 3600:
        raise RuntimeError(f"Expected 3,600 alpha-density candidates, found {len(rows)}")
    for candidate in rows:
        source_id = candidate["candidate_id"]
        candidate_id = f"cat1a_color_alpha_density__{source_id}"
        density = float(candidate["density_g_per_cm3"])
        volume_by_berry = candidate_volume_predictions_from_geometry(
            candidate, coefficients, apply_depth_multiplier=False
        )
        parameters = {
            "mask_method": "red_color_contour_refined_v1",
            "slice_width_px": float(candidate["slice_width_px"]),
            "depth_statistic": candidate["depth_statistic"],
            "track_aggregation": candidate["track_aggregation"],
            "hidden_thickness_ratio_alpha": float(
                candidate["hidden_thickness_ratio_alpha"]
            ),
            "density_g_per_ml": density,
            "historical_parameter_pair_id": int(candidate["parameter_pair_id"]),
        }
        registry.append(
            registry_row(
                candidate_id=candidate_id,
                category_number=1,
                category_name="Deterministic Slice Integration",
                family="red_contour_alpha_density_original_3600",
                source_candidate_id=source_id,
                source_path=source,
                density_g_per_ml=density,
                density_draw_index=None,
                conversion_rule="historical direct volume_ml * sampled_density_g_per_ml",
                parameters=parameters,
            )
        )
        for berry_id, volume in volume_by_berry.items():
            predictions.append(
                prediction_row(
                    candidate_id,
                    1,
                    berry_id,
                    volume * density,
                    measurements,
                    volume,
                )
            )


def add_top_volume_sweep_candidates(
    *,
    registry: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    ranking_rows: list[dict[str, Any]],
    prediction_lookup: dict[str, dict[str, float]],
    measurements: dict[str, dict[str, float | None]],
    family: str,
    candidate_prefix: str,
    source_path: Path,
    seed: int,
) -> None:
    top = ranking_rows[:100]
    densities = sample_positive_densities(500, seed).reshape(100, 5)
    for source_index, source_candidate in enumerate(top):
        source_id = source_candidate["candidate_id"]
        parameters = {
            key: (
                float(source_candidate[key])
                if key
                in {
                    "slice_width_px",
                    "hidden_thickness_ratio_alpha",
                    "depth_multiplier",
                }
                else source_candidate[key]
            )
            for key in (
                "slice_width_px",
                "depth_statistic",
                "track_aggregation",
                "hidden_thickness_ratio_alpha",
                "depth_multiplier",
            )
        }
        for draw_index, density in enumerate(densities[source_index], start=1):
            candidate_id = (
                f"{candidate_prefix}__{source_id}__density{draw_index:02d}"
            )
            registry.append(
                registry_row(
                    candidate_id=candidate_id,
                    category_number=1,
                    category_name="Deterministic Slice Integration",
                    family=family,
                    source_candidate_id=source_id,
                    source_path=source_path,
                    density_g_per_ml=float(density),
                    density_draw_index=draw_index,
                    conversion_rule="predicted_volume_ml * sampled_density_g_per_ml",
                    parameters={**parameters, "density_g_per_ml": float(density)},
                    source_volume_huber_rank=int(source_candidate["volume_huber_rank"]),
                    source_volume_huber_loss=float(source_candidate["volume_huber_loss"]),
                )
            )
            for berry_id, volume in prediction_lookup[source_id].items():
                predictions.append(
                    prediction_row(
                        candidate_id,
                        1,
                        berry_id,
                        volume * float(density),
                        measurements,
                        volume,
                    )
                )


def predictions_from_long_csv(path: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, float]]]:
    rows = read_csv(path)
    by_candidate: dict[str, dict[str, float]] = {}
    candidate_metadata: dict[str, dict[str, str]] = {}
    metadata_fields = (
        "candidate_id",
        "slice_width_px",
        "depth_statistic",
        "track_aggregation",
        "parameter_pair_id",
        "hidden_thickness_ratio_alpha",
        "depth_multiplier",
    )
    for row in rows:
        candidate_id = row["candidate_id"]
        by_candidate.setdefault(candidate_id, {})[row["physical_berry_id"]] = float(
            row["predicted_volume_ml"]
        )
        candidate_metadata.setdefault(
            candidate_id, {field: row[field] for field in metadata_fields}
        )
    return list(candidate_metadata.values()), by_candidate


def add_calibrated_volume_models(
    *,
    registry: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    measurements: dict[str, dict[str, float | None]],
    models: Iterable[tuple[str, Path, str, int, str]],
    seed: int,
) -> None:
    models = list(models)
    densities = sample_positive_densities(len(models) * 10, seed).reshape(len(models), 10)
    for model_index, (source_id, path, volume_column, category, family) in enumerate(models):
        rows = read_csv(path)
        if len(rows) != 11:
            raise RuntimeError(f"Expected 11 VGGT predictions in {path}, found {len(rows)}")
        for draw_index, density in enumerate(densities[model_index], start=1):
            candidate_id = f"cat{category}_{source_id}__density{draw_index:02d}"
            registry.append(
                registry_row(
                    candidate_id=candidate_id,
                    category_number=category,
                    category_name=(
                        "Original VGGT Convex-Hull Reconstruction"
                        if category == 2
                        else "Repaired VGGT Reconstruction"
                        if category == 3
                        else "New VGGT Voxel-160 Calibrations"
                    ),
                    family=family,
                    source_candidate_id=source_id,
                    source_path=path,
                    density_g_per_ml=float(density),
                    density_draw_index=draw_index,
                    conversion_rule="calibrated_volume_ml * sampled_density_g_per_ml",
                    parameters={
                        "volume_source": source_id,
                        "density_g_per_ml": float(density),
                    },
                )
            )
            for row in rows:
                volume = float(row[volume_column])
                berry_id = row["physical_berry_id"]
                predictions.append(
                    prediction_row(
                        candidate_id,
                        category,
                        berry_id,
                        volume * float(density),
                        measurements,
                        volume,
                    )
                )


def add_direct_weight_model(
    registry: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    measurements: dict[str, dict[str, float | None]],
) -> None:
    source = FINAL_PROTOTYPE_ROOT / "sam2_area_depthpro_huber_weight_predictions.csv"
    model_json = FINAL_PROTOTYPE_ROOT / "sam2_area_depthpro_huber_weight.json"
    model = json.loads(model_json.read_text(encoding="utf-8"))
    candidate_id = "cat5_direct_sam2_area_depthpro_huber_weight"
    registry.append(
        registry_row(
            candidate_id=candidate_id,
            category_number=5,
            category_name="Direct SAM2 + Depth Pro Weight Model",
            family="direct_sam2_area_depthpro_huber_weight",
            source_candidate_id=model["model"],
            source_path=source,
            density_g_per_ml=None,
            density_draw_index=None,
            conversion_rule="native direct prediction in grams; no density conversion",
            parameters={
                "equation": model["equation"],
                "huber_delta_g": model["huber_delta_g"],
                "raw_coefficients": model["raw_coefficients"],
            },
        )
    )
    rows = read_csv(source)
    if len(rows) != 11:
        raise RuntimeError(f"Expected 11 direct-weight predictions, found {len(rows)}")
    for row in rows:
        berry_id = row["physical_berry_id"]
        predictions.append(
            prediction_row(
                candidate_id,
                5,
                berry_id,
                float(row["predicted_weight_g"]),
                measurements,
                None,
            )
        )


def run(output_root: Path) -> dict[str, Any]:
    measurements = load_measurements()
    registry: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []

    add_existing_alpha_density_candidates(registry, predictions, measurements)

    color_source = COLOR_DEPTH_SCALE_ROOT / "candidate_volume_metrics_ranked.csv"
    color_candidates = read_csv(color_source)
    color_coefficients = geometry_coefficients(
        COLOR_ALPHA_DENSITY_ROOT / "per_observation_geometry_variants.csv"
    )
    color_prediction_lookup = {
        row["candidate_id"]: candidate_volume_predictions_from_geometry(
            row, color_coefficients, apply_depth_multiplier=True
        )
        for row in color_candidates
    }
    color_huber = volume_huber_ranking(
        color_candidates, color_prediction_lookup, measurements
    )
    add_top_volume_sweep_candidates(
        registry=registry,
        predictions=predictions,
        ranking_rows=color_huber,
        prediction_lookup=color_prediction_lookup,
        measurements=measurements,
        family="red_contour_alpha_depth_multiplier_top100_huber_x5_density",
        candidate_prefix="cat1b_color_depthscale",
        source_path=color_source,
        seed=BASE_RANDOM_SEED + 1,
    )

    sam2_source = SAM2_DEPTH_SCALE_ROOT / "all_candidate_per_berry_predictions.csv"
    sam2_candidates, sam2_prediction_lookup = predictions_from_long_csv(sam2_source)
    sam2_huber = volume_huber_ranking(
        sam2_candidates, sam2_prediction_lookup, measurements
    )
    add_top_volume_sweep_candidates(
        registry=registry,
        predictions=predictions,
        ranking_rows=sam2_huber,
        prediction_lookup=sam2_prediction_lookup,
        measurements=measurements,
        family="sam2_alpha_depth_multiplier_top100_huber_x5_density",
        candidate_prefix="cat1c_sam2_depthscale",
        source_path=sam2_source,
        seed=BASE_RANDOM_SEED + 2,
    )

    original_vggt_models = [
        (
            "vggt_convex_hull_zero_intercept",
            ORIGINAL_VGGT_ROOT / "convex_hull_volume_scale_calibration.csv",
            "fitted_volume_ml",
            2,
            "vggt_convex_hull_zero_intercept",
        ),
        (
            "vggt_convex_hull_affine",
            ORIGINAL_VGGT_ROOT / "convex_hull_affine_volume_calibration.csv",
            "fitted_volume_ml",
            2,
            "vggt_convex_hull_affine",
        ),
    ]
    add_calibrated_volume_models(
        registry=registry,
        predictions=predictions,
        measurements=measurements,
        models=original_vggt_models,
        seed=BASE_RANDOM_SEED + 3,
    )

    repaired_models: list[tuple[str, Path, str, int, str]] = []
    for resolution in (96, 128, 160):
        for calibration in ("zero_intercept", "affine"):
            source_id = f"vggt_voxel{resolution:03d}_{calibration}"
            repaired_models.append(
                (
                    source_id,
                    REPAIRED_VGGT_ROOT
                    / f"voxel_{resolution:03d}_native_volume_{calibration}_calibration.csv",
                    "fitted_volume_ml",
                    3,
                    source_id,
                )
            )
    add_calibrated_volume_models(
        registry=registry,
        predictions=predictions,
        measurements=measurements,
        models=repaired_models,
        seed=BASE_RANDOM_SEED + 4,
    )

    new_models = [
        (
            "vggt_voxel160_quadratic",
            FINAL_PROTOTYPE_ROOT / "vggt_voxel160_quadratic_predictions.csv",
            "predicted_value",
            4,
            "vggt_voxel160_quadratic",
        )
    ]
    add_calibrated_volume_models(
        registry=registry,
        predictions=predictions,
        measurements=measurements,
        models=new_models,
        seed=BASE_RANDOM_SEED + 5,
    )

    add_direct_weight_model(registry, predictions, measurements)

    registry.sort(key=lambda row: row["candidate_id"])
    predictions.sort(key=lambda row: (row["candidate_id"], row["physical_berry_id"]))
    expected_counts = {1: 4600, 2: 20, 3: 60, 4: 10, 5: 1}
    actual_counts = {
        category: sum(int(row["category_number"]) == category for row in registry)
        for category in expected_counts
    }
    if actual_counts != expected_counts:
        raise RuntimeError(f"Candidate counts disagree: {actual_counts} != {expected_counts}")
    if len(registry) != 4691:
        raise RuntimeError(f"Expected 4,691 candidates, found {len(registry)}")
    if len({row["candidate_id"] for row in registry}) != len(registry):
        raise RuntimeError("Candidate IDs are not unique")
    if len(predictions) != 4691 * 11:
        raise RuntimeError(
            f"Expected {4691 * 11:,} candidate-berry predictions, found {len(predictions):,}"
        )
    if not all(np.isfinite(float(row["predicted_weight_g"])) for row in predictions):
        raise RuntimeError("Non-finite weight prediction found")

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "candidate_registry.csv", registry)
    write_csv(output_root / "berry_weight_predictions.csv", predictions)
    write_csv(output_root / "color_depthscale_volume_huber_ranking.csv", color_huber)
    write_csv(output_root / "sam2_depthscale_volume_huber_ranking.csv", sam2_huber)
    exclusions = [
        {
            "candidate": "VGGT voxel-160 capped affine",
            "reason": "explicitly rejected by user before unified comparison",
            "source": str(
                (FINAL_PROTOTYPE_ROOT / "vggt_voxel160_capped_affine.json").resolve()
            ),
        },
        {
            "candidate": "raw original VGGT convex-hull native volume",
            "reason": "native arbitrary volume units are not calibrated milliliters",
            "source": str(
                (ORIGINAL_VGGT_ROOT / "surfaces/volume_summary.csv").resolve()
            ),
        },
    ]
    write_csv(output_root / "excluded_candidates.csv", exclusions)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "unit_conversion_and_pruning_complete_no_cross_candidate_analysis",
        "output_unit": "g",
        "evaluation_status": "in_sample_calibration_only",
        "ground_truth_weight_berries": 11,
        "ground_truth_volume_berries": 10,
        "density_distribution": {
            "type": "gaussian",
            "mean_g_per_ml": DENSITY_MEAN,
            "standard_deviation_g_per_ml": DENSITY_STD,
            "nonpositive_values": "rejected_and_resampled",
        },
        "base_random_seed": BASE_RANDOM_SEED,
        "volume_pruning_metric": {
            "name": "mean_huber_loss",
            "delta_ml": HUBER_DELTA_ML,
            "berry_count": 10,
        },
        "candidate_counts_by_category": actual_counts,
        "candidate_count": len(registry),
        "candidate_berry_prediction_count": len(predictions),
        "newly_density_converted_candidate_count": 1090,
        "historical_gram_candidate_count": 3600,
        "native_direct_weight_candidate_count": 1,
        "count_correction": (
            "The requested 4,711 total assumed both the rejected capped-affine model "
            "and the uncalibrated raw VGGT proxy. Honoring both exclusion instructions "
            "produces 4,691 candidates."
        ),
        "files": {
            "registry": str((output_root / "candidate_registry.csv").resolve()),
            "predictions": str((output_root / "berry_weight_predictions.csv").resolve()),
            "exclusions": str((output_root / "excluded_candidates.csv").resolve()),
        },
    }
    write_json(output_root / "summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args().output_root.resolve()), indent=2, sort_keys=True))
