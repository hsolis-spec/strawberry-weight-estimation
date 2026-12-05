"""Refit only the VGGT families in the final 1,591-candidate training set.

The deterministic and direct-weight candidates are copied unchanged. VGGT
volume calibrations are refit from the eight-view native geometry proxies, and
the exact historical density draws and candidate IDs are retained.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_ROOT = PROJECT_ROOT / "reports/final_pruned_weight_candidates_nov7"
DEFAULT_PROXY_CSV = (
    PROJECT_ROOT
    / "reports/vggt_8view_recalibration_nov17/all_11_eight_view_native_proxies.csv"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "reports/final_pruned_weight_candidates_8view_vggt_nov17"
)

VGGT_FAMILIES: dict[str, tuple[str, str]] = {
    "vggt_convex_hull_zero_intercept": (
        "convex_hull_native_volume",
        "zero_intercept",
    ),
    "vggt_convex_hull_affine": ("convex_hull_native_volume", "affine"),
    "vggt_voxel096_zero_intercept": (
        "voxel_096_native_volume",
        "zero_intercept",
    ),
    "vggt_voxel096_affine": ("voxel_096_native_volume", "affine"),
    "vggt_voxel128_zero_intercept": (
        "voxel_128_native_volume",
        "zero_intercept",
    ),
    "vggt_voxel128_affine": ("voxel_128_native_volume", "affine"),
    "vggt_voxel160_zero_intercept": (
        "voxel_160_native_volume",
        "zero_intercept",
    ),
    "vggt_voxel160_affine": ("voxel_160_native_volume", "affine"),
    "vggt_voxel160_quadratic": ("voxel_160_native_volume", "quadratic"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    residuals = predicted - actual
    denominator = float(np.sum(np.square(actual - actual.mean())))
    return {
        "mae_ml": float(np.mean(np.abs(residuals))),
        "mse_ml2": float(np.mean(np.square(residuals))),
        "rmse_ml": float(np.sqrt(np.mean(np.square(residuals)))),
        "bias_ml": float(np.mean(residuals)),
        "maximum_absolute_error_ml": float(np.max(np.abs(residuals))),
        "r2_in_sample": (
            1.0 - float(np.sum(np.square(residuals))) / denominator
            if denominator
            else float("nan")
        ),
    }


def fit_quadratic(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    center = float(x.mean())
    scale = float(x.std())
    if scale <= 0:
        raise ValueError("Quadratic input has zero variance")
    z = (x - center) / scale
    standardized = np.linalg.lstsq(
        np.column_stack((np.square(z), z, np.ones_like(z))), y, rcond=None
    )[0]
    alpha, beta, gamma = standardized
    raw = np.asarray(
        [
            alpha / scale**2,
            (-2.0 * alpha * center / scale**2) + (beta / scale),
            (alpha * center**2 / scale**2) - (beta * center / scale) + gamma,
        ],
        dtype=np.float64,
    )
    return raw, standardized, center, scale


def fit_family(
    family: str,
    native_column: str,
    fit_type: str,
    proxy_rows: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, float]]:
    measured = [row for row in proxy_rows if row["recorded_volume_ml"]]
    if len(measured) != 10:
        raise RuntimeError(f"Expected 10 volume measurements, found {len(measured)}")
    x = np.asarray([float(row[native_column]) for row in measured], dtype=np.float64)
    y = np.asarray([float(row["recorded_volume_ml"]) for row in measured], dtype=np.float64)

    standardized: dict[str, float] | None = None
    if fit_type == "zero_intercept":
        slope = float(np.dot(x, y) / np.dot(x, x))
        intercept = 0.0
        coefficients = {"slope": slope, "intercept_ml": intercept}
        predict = lambda values: slope * values
        equation = "volume_ml = slope * native_volume"
    elif fit_type == "affine":
        slope, intercept = np.linalg.lstsq(
            np.column_stack((x, np.ones_like(x))), y, rcond=None
        )[0]
        slope, intercept = float(slope), float(intercept)
        coefficients = {"slope": slope, "intercept_ml": intercept}
        predict = lambda values: slope * values + intercept
        equation = "volume_ml = slope * native_volume + intercept_ml"
    elif fit_type == "quadratic":
        raw, standardized_raw, center, scale = fit_quadratic(x, y)
        coefficients = {
            "a": float(raw[0]),
            "b": float(raw[1]),
            "c": float(raw[2]),
        }
        standardized = {
            "x_center": center,
            "x_scale": scale,
            "a": float(standardized_raw[0]),
            "b": float(standardized_raw[1]),
            "c": float(standardized_raw[2]),
        }
        predict = lambda values: raw[0] * np.square(values) + raw[1] * values + raw[2]
        equation = "volume_ml = a * native_volume^2 + b * native_volume + c"
    else:
        raise ValueError(f"Unknown fit type: {fit_type}")

    fit_predictions = predict(x)
    all_native = np.asarray(
        [float(row[native_column]) for row in proxy_rows], dtype=np.float64
    )
    all_predictions = predict(all_native)
    prediction_rows: list[dict[str, Any]] = []
    prediction_lookup: dict[str, float] = {}
    for source, native, predicted in zip(proxy_rows, all_native, all_predictions):
        berry_id = source["physical_berry_id"]
        recorded = source["recorded_volume_ml"]
        prediction_lookup[berry_id] = float(predicted)
        prediction_rows.append(
            {
                "physical_berry_id": berry_id,
                "native_volume_units_cubed": float(native),
                "recorded_volume_ml": recorded,
                "fitted_volume_ml": float(predicted),
                "signed_error_ml": (
                    "" if not recorded else float(predicted) - float(recorded)
                ),
                "absolute_error_ml": (
                    "" if not recorded else abs(float(predicted) - float(recorded))
                ),
            }
        )

    model = {
        "family": family,
        "evaluation_status": "in_sample_calibration_only",
        "view_count_per_berry": 8,
        "fit_berry_count": 10,
        "prediction_berry_count": 11,
        "native_volume_column": native_column,
        "calibration_model": fit_type,
        "equation": equation,
        "coefficients": coefficients,
        "standardized_fit": standardized,
        "metrics_ml": regression_metrics(y, fit_predictions),
    }
    return model, prediction_rows, prediction_lookup


def prediction_row(
    base: dict[str, str],
    predicted_volume_ml: float,
    density_g_per_ml: float,
) -> dict[str, Any]:
    predicted_weight = predicted_volume_ml * density_g_per_ml
    measured_weight = float(base["recorded_weight_g"])
    return {
        "candidate_id": base["candidate_id"],
        "category_number": base["category_number"],
        "physical_berry_id": base["physical_berry_id"],
        "recorded_weight_g": measured_weight,
        "predicted_weight_g": predicted_weight,
        "signed_weight_error_g": predicted_weight - measured_weight,
        "absolute_weight_error_g": abs(predicted_weight - measured_weight),
        "recorded_volume_ml": base["recorded_volume_ml"],
        "predicted_volume_ml": predicted_volume_ml,
    }


def run(base_root: Path, proxy_csv: Path, output_root: Path) -> dict[str, Any]:
    base_registry = read_csv(base_root / "candidate_registry.csv")
    base_predictions = read_csv(base_root / "berry_weight_predictions.csv")
    proxy_rows = read_csv(proxy_csv)
    if len(base_registry) != 1591 or len(base_predictions) != 1591 * 11:
        raise RuntimeError("Base candidate dataset does not contain 1,591 x 11 rows")
    if len(proxy_rows) != 11:
        raise RuntimeError(f"Expected 11 eight-view proxy rows, found {len(proxy_rows)}")

    proxy_ids = {row["physical_berry_id"] for row in proxy_rows}
    if len(proxy_ids) != 11:
        raise RuntimeError("Eight-view proxy IDs are not unique")

    fit_root = output_root / "vggt_8view_fits"
    models: dict[str, dict[str, Any]] = {}
    volume_predictions: dict[str, dict[str, float]] = {}
    source_paths: dict[str, Path] = {}
    for family, (native_column, fit_type) in VGGT_FAMILIES.items():
        model, rows, lookup = fit_family(family, native_column, fit_type, proxy_rows)
        model_path = fit_root / f"{family}.json"
        prediction_path = fit_root / f"{family}_predictions.csv"
        write_json(model_path, model)
        write_csv(prediction_path, rows)
        models[family] = model
        volume_predictions[family] = lookup
        source_paths[family] = prediction_path.resolve()

    registry_by_candidate = {row["candidate_id"]: row for row in base_registry}
    family_by_candidate = {row["candidate_id"]: row["family"] for row in base_registry}
    vggt_candidate_ids = {
        row["candidate_id"]
        for row in base_registry
        if row["family"] in VGGT_FAMILIES
    }
    if len(vggt_candidate_ids) != 90:
        raise RuntimeError(f"Expected 90 VGGT candidates, found {len(vggt_candidate_ids)}")
    family_counts = {
        family: sum(row["family"] == family for row in base_registry)
        for family in VGGT_FAMILIES
    }
    if any(count != 10 for count in family_counts.values()):
        raise RuntimeError(f"Expected 10 candidates per VGGT family: {family_counts}")

    revised_registry: list[dict[str, Any]] = []
    for base in base_registry:
        row: dict[str, Any] = dict(base)
        family = row["family"]
        if family in VGGT_FAMILIES:
            density = float(row["density_g_per_ml"])
            row["source_path"] = str(source_paths[family])
            row["conversion_rule"] = (
                "eight_view_refit_volume_ml * preserved_sampled_density_g_per_ml"
            )
            row["evaluation_status"] = "in_sample_8view_recalibration_only"
            row["parameters_json"] = json.dumps(
                {
                    "volume_source": family,
                    "density_g_per_ml": density,
                    "view_count_per_berry": 8,
                    "calibration_model": models[family]["calibration_model"],
                    "native_volume_column": models[family]["native_volume_column"],
                    "coefficients": models[family]["coefficients"],
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        revised_registry.append(row)

    base_prediction_lookup = {
        (row["candidate_id"], row["physical_berry_id"]): row
        for row in base_predictions
    }
    revised_predictions: list[dict[str, Any]] = []
    for base in base_predictions:
        candidate_id = base["candidate_id"]
        family = family_by_candidate[candidate_id]
        if family not in VGGT_FAMILIES:
            revised_predictions.append(dict(base))
            continue
        density = float(registry_by_candidate[candidate_id]["density_g_per_ml"])
        berry_id = base["physical_berry_id"]
        revised_predictions.append(
            prediction_row(base, volume_predictions[family][berry_id], density)
        )

    revised_registry.sort(key=lambda row: row["candidate_id"])
    revised_predictions.sort(
        key=lambda row: (row["candidate_id"], row["physical_berry_id"])
    )
    write_csv(
        output_root / "candidate_registry.csv",
        revised_registry,
        fields=list(base_registry[0]),
    )
    write_csv(
        output_root / "berry_weight_predictions.csv",
        revised_predictions,
        fields=list(base_predictions[0]),
    )

    non_vggt_candidates = set(registry_by_candidate) - vggt_candidate_ids
    for candidate_id in non_vggt_candidates:
        original = registry_by_candidate[candidate_id]
        revised = next(
            row for row in revised_registry if row["candidate_id"] == candidate_id
        )
        if original != revised:
            raise RuntimeError(f"Non-VGGT registry row changed: {candidate_id}")
    for key, original in base_prediction_lookup.items():
        if key[0] in non_vggt_candidates:
            revised = next(
                row
                for row in revised_predictions
                if (row["candidate_id"], row["physical_berry_id"]) == key
            )
            if original != revised:
                raise RuntimeError(f"Non-VGGT prediction changed: {key}")

    summary = {
        "operation": "replace_only_vggt_predictions_with_eight_view_refits",
        "base_root": str(base_root.resolve()),
        "proxy_csv": str(proxy_csv.resolve()),
        "candidate_count": len(revised_registry),
        "prediction_count": len(revised_predictions),
        "unchanged_non_vggt_candidate_count": len(non_vggt_candidates),
        "refit_vggt_candidate_count": len(vggt_candidate_ids),
        "refit_vggt_family_count": len(VGGT_FAMILIES),
        "density_protocol": (
            "Preserved exact density_g_per_ml values and draw indices from the "
            "original final pruned registry."
        ),
        "family_counts": family_counts,
        "fits": models,
    }
    write_json(output_root / "summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument("--proxy-csv", type=Path, default=DEFAULT_PROXY_CSV)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run(
        args.base_root.resolve(), args.proxy_csv.resolve(), args.output_root.resolve()
    )
    print(
        f"Refit {result['refit_vggt_family_count']} VGGT families and preserved "
        f"{result['unchanged_non_vggt_candidate_count']} non-VGGT candidates"
    )
