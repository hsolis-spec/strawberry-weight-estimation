"""Fit the final requested VGGT and SAM2-plus-Depth-Pro prototypes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import lsq_linear, minimize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VGGT_SUMMARY = (
    PROJECT_ROOT
    / "reports/vggt_repair_sam3d_objects_nov2/vggt_repair/repair_volume_summary.csv"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)
DEFAULT_FEATURES = (
    PROJECT_ROOT
    / "reports/final_weight_prototypes_nov5/sam2_max_area_masked_depth_features.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/final_weight_prototypes_nov5"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    errors = predicted - actual
    denominator = float(np.sum(np.square(actual - actual.mean())))
    return {
        "mae": float(np.mean(np.abs(errors))),
        "mse": float(np.mean(np.square(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(np.mean(errors)),
        "maximum_absolute_error": float(np.max(np.abs(errors))),
        "r2": 1.0 - float(np.sum(np.square(errors))) / denominator,
    }


def huber_losses(residuals: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(residuals)
    return np.where(
        absolute <= delta,
        0.5 * np.square(residuals),
        delta * (absolute - 0.5 * delta),
    )


def fit_capped_affine(
    x: np.ndarray,
    y: np.ndarray,
    *,
    intercept_min: float,
    intercept_max: float,
) -> tuple[float, float]:
    design = np.column_stack((x, np.ones_like(x)))
    result = lsq_linear(
        design,
        y,
        bounds=([0.0, intercept_min], [np.inf, intercept_max]),
        method="trf",
    )
    if not result.success:
        raise RuntimeError(f"Capped affine fit failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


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


def quadratic_predictions(x: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return coefficients[0] * np.square(x) + coefficients[1] * x + coefficients[2]


def huber_design(x_standardized: np.ndarray, y_standardized: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (
            np.square(x_standardized),
            x_standardized,
            np.square(y_standardized),
            y_standardized,
            x_standardized * y_standardized,
            np.ones_like(x_standardized),
        )
    )


def fit_huber_polynomial(
    x: np.ndarray,
    y: np.ndarray,
    target: np.ndarray,
    *,
    delta: float,
) -> dict[str, Any]:
    x_center, y_center = float(x.mean()), float(y.mean())
    x_scale, y_scale = float(x.std()), float(y.std())
    if x_scale <= 0 or y_scale <= 0:
        raise ValueError("Huber polynomial features must have nonzero variance")
    zx = (x - x_center) / x_scale
    zy = (y - y_center) / y_scale
    design = huber_design(zx, zy)
    initial = np.linalg.lstsq(design, target, rcond=None)[0]

    def objective(coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        residuals = design @ coefficients - target
        loss = float(np.mean(huber_losses(residuals, delta)))
        psi = np.clip(residuals, -delta, delta)
        gradient = design.T @ psi / len(target)
        return loss, gradient

    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 10000, "ftol": 1e-14, "gtol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Huber polynomial fit failed: {result.message}")
    A, B, C, D, E, F = result.x
    raw = np.asarray(
        [
            A / x_scale**2,
            (-2.0 * A * x_center / x_scale**2)
            + (B / x_scale)
            - (E * y_center / (x_scale * y_scale)),
            C / y_scale**2,
            (-2.0 * C * y_center / y_scale**2)
            + (D / y_scale)
            - (E * x_center / (x_scale * y_scale)),
            E / (x_scale * y_scale),
            (A * x_center**2 / x_scale**2)
            - (B * x_center / x_scale)
            + (C * y_center**2 / y_scale**2)
            - (D * y_center / y_scale)
            + (E * x_center * y_center / (x_scale * y_scale))
            + F,
        ],
        dtype=np.float64,
    )
    raw_predictions = (
        raw[0] * np.square(x)
        + raw[1] * x
        + raw[2] * np.square(y)
        + raw[3] * y
        + raw[4] * x * y
        + raw[5]
    )
    if not np.allclose(raw_predictions, design @ result.x, rtol=1e-8, atol=1e-8):
        raise RuntimeError("Raw and standardized Huber equations disagree")
    return {
        "raw_coefficients": raw,
        "standardized_coefficients": result.x,
        "x_center": x_center,
        "x_scale": x_scale,
        "y_center": y_center,
        "y_scale": y_scale,
        "predictions": raw_predictions,
        "mean_huber_loss": float(np.mean(huber_losses(raw_predictions - target, delta))),
        "optimizer_iterations": int(result.nit),
    }


def prediction_rows(
    berry_ids: list[str],
    inputs: np.ndarray,
    measurements: dict[str, dict[str, str]],
    predictions: np.ndarray,
    measurement_key: str,
    input_key: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for berry_id, input_value, predicted in zip(berry_ids, inputs, predictions):
        raw_actual = measurements.get(berry_id, {}).get(measurement_key, "")
        actual = None if raw_actual in ("", None) else float(raw_actual)
        rows.append(
            {
                "physical_berry_id": berry_id,
                input_key: float(input_value),
                measurement_key: "" if actual is None else actual,
                "predicted_value": float(predicted),
                "signed_error": "" if actual is None else float(predicted - actual),
                "absolute_error": "" if actual is None else float(abs(predicted - actual)),
            }
        )
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    measurements = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.measurements_csv).resolve())
    }
    vggt_rows = read_csv(Path(args.vggt_summary).resolve())
    all_vggt = [
        (row["physical_berry_id"], float(row[args.native_volume_column]))
        for row in vggt_rows
        if row.get(args.native_volume_column, "")
    ]
    volume_pairs = [
        (berry_id, native, float(measurements[berry_id]["recorded_volume_ml"]))
        for berry_id, native in all_vggt
        if measurements[berry_id].get("recorded_volume_ml", "")
    ]
    x_volume = np.asarray([row[1] for row in volume_pairs], dtype=np.float64)
    y_volume = np.asarray([row[2] for row in volume_pairs], dtype=np.float64)

    capped_slope, capped_intercept = fit_capped_affine(
        x_volume,
        y_volume,
        intercept_min=args.intercept_min_ml,
        intercept_max=args.intercept_max_ml,
    )
    all_ids = [row[0] for row in all_vggt]
    all_native = np.asarray([row[1] for row in all_vggt], dtype=np.float64)
    capped_all_predictions = capped_slope * all_native + capped_intercept
    capped_fit_predictions = capped_slope * x_volume + capped_intercept
    capped_rows = prediction_rows(
        all_ids,
        all_native,
        measurements,
        capped_all_predictions,
        "recorded_volume_ml",
        "voxel_160_native_volume",
    )
    capped_output = {
        "evaluation_status": "in_sample_calibration_only",
        "model": "VGGT_voxel160repair_affine_intercept_capped",
        "equation": "volume_ml = slope * voxel_160_native_volume + intercept_ml",
        "intercept_bounds_ml": [args.intercept_min_ml, args.intercept_max_ml],
        "slope": capped_slope,
        "intercept_ml": capped_intercept,
        "berry_count": len(volume_pairs),
        "metrics_ml": regression_metrics(y_volume, capped_fit_predictions),
    }
    write_json(output_root / "vggt_voxel160_capped_affine.json", capped_output)
    write_csv(output_root / "vggt_voxel160_capped_affine_predictions.csv", capped_rows)

    quadratic_raw, quadratic_standardized, x_center, x_scale = fit_quadratic(
        x_volume, y_volume
    )
    quadratic_all_predictions = quadratic_predictions(all_native, quadratic_raw)
    quadratic_fit_predictions = quadratic_predictions(x_volume, quadratic_raw)
    quadratic_rows = prediction_rows(
        all_ids,
        all_native,
        measurements,
        quadratic_all_predictions,
        "recorded_volume_ml",
        "voxel_160_native_volume",
    )
    quadratic_output = {
        "evaluation_status": "in_sample_calibration_only",
        "model": "VGGT_voxel160repair_quadratic",
        "equation": "volume_ml = a*x^2 + b*x + c",
        "x_definition": "voxel_160_native_volume",
        "raw_coefficients": {
            "a": float(quadratic_raw[0]),
            "b": float(quadratic_raw[1]),
            "c": float(quadratic_raw[2]),
        },
        "standardized_fit": {
            "x_center": x_center,
            "x_scale": x_scale,
            "a": float(quadratic_standardized[0]),
            "b": float(quadratic_standardized[1]),
            "c": float(quadratic_standardized[2]),
        },
        "berry_count": len(volume_pairs),
        "metrics_ml": regression_metrics(y_volume, quadratic_fit_predictions),
    }
    write_json(output_root / "vggt_voxel160_quadratic.json", quadratic_output)
    write_csv(output_root / "vggt_voxel160_quadratic_predictions.csv", quadratic_rows)

    feature_rows = read_csv(Path(args.features_csv).resolve())
    x_area = np.asarray([float(row["sam2_mask_area_px"]) for row in feature_rows])
    y_depth = np.asarray(
        [float(row["median_masked_depth_pro_m"]) for row in feature_rows]
    )
    weight = np.asarray([float(row["recorded_weight_g"]) for row in feature_rows])
    huber = fit_huber_polynomial(
        x_area, y_depth, weight, delta=args.huber_delta_g
    )
    huber_metrics = regression_metrics(weight, huber["predictions"])
    huber_rows: list[dict[str, Any]] = []
    for row, predicted in zip(feature_rows, huber["predictions"]):
        actual = float(row["recorded_weight_g"])
        huber_rows.append(
            {
                "physical_berry_id": row["physical_berry_id"],
                "selected_frame_index": int(row["selected_frame_index"]),
                "sam2_mask_area_px": float(row["sam2_mask_area_px"]),
                "median_masked_depth_pro_m": float(row["median_masked_depth_pro_m"]),
                "recorded_weight_g": actual,
                "predicted_weight_g": float(predicted),
                "signed_error_g": float(predicted - actual),
                "absolute_error_g": float(abs(predicted - actual)),
                "huber_loss_delta_5g": float(
                    huber_losses(np.asarray([predicted - actual]), args.huber_delta_g)[0]
                ),
            }
        )
    raw = huber["raw_coefficients"]
    huber_output = {
        "evaluation_status": "in_sample_calibration_only",
        "model": "SAM2_max_area_plus_DepthPro_quadratic_Huber_weight",
        "equation": "weight_g = a*x^2 + b*x + c*y^2 + d*y + e*x*y + f",
        "x_definition": "maximum non-edge-clipped SAM2 mask area in pixels among prepared views",
        "y_definition": "median Depth Pro meters inside that SAM2 mask",
        "huber_delta_g": args.huber_delta_g,
        "raw_coefficients": {
            "a": float(raw[0]),
            "b": float(raw[1]),
            "c": float(raw[2]),
            "d": float(raw[3]),
            "e": float(raw[4]),
            "f": float(raw[5]),
        },
        "standardization": {
            "x_center": huber["x_center"],
            "x_scale": huber["x_scale"],
            "y_center": huber["y_center"],
            "y_scale": huber["y_scale"],
            "standardized_coefficients": [
                float(value) for value in huber["standardized_coefficients"]
            ],
        },
        "berry_count": len(feature_rows),
        "mean_huber_loss": huber["mean_huber_loss"],
        "optimizer_iterations": huber["optimizer_iterations"],
        "metrics_g": huber_metrics,
    }
    write_json(output_root / "sam2_area_depthpro_huber_weight.json", huber_output)
    write_csv(output_root / "sam2_area_depthpro_huber_weight_predictions.csv", huber_rows)

    summary = {
        "status": "three_requested_prototypes_built_no_cross_candidate_comparison",
        "vggt_input": args.native_volume_column,
        "capped_affine": capped_output,
        "quadratic": quadratic_output,
        "sam2_depthpro_huber_weight": huber_output,
    }
    write_json(output_root / "prototype_build_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vggt-summary", type=Path, default=DEFAULT_VGGT_SUMMARY)
    parser.add_argument("--measurements-csv", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--features-csv", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--native-volume-column", default="voxel_160_native_volume")
    parser.add_argument("--intercept-min-ml", type=float, default=0.0)
    parser.add_argument("--intercept-max-ml", type=float, default=5.0)
    parser.add_argument("--huber-delta-g", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    result = run(parse_args())
    print(json.dumps(result, indent=2))
