"""Apply the frozen Direct SAM2 + Depth Pro weight equation to LS dev berries."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


HUBER_DELTA_G = 5.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def direct_weight(x: float, y: float, coefficients: dict[str, float]) -> float:
    return (
        coefficients["a"] * x**2
        + coefficients["b"] * x
        + coefficients["c"] * y**2
        + coefficients["d"] * y
        + coefficients["e"] * x * y
        + coefficients["f"]
    )


def huber_value(residual: float, delta: float = HUBER_DELTA_G) -> float:
    absolute = abs(residual)
    if absolute <= delta:
        return 0.5 * residual**2
    return delta * (absolute - 0.5 * delta)


def letterbox(image: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (
            max(1, int(round(image.shape[1] * scale))),
            max(1, int(round(image.shape[0] * scale))),
        ),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def render_audit(rows: list[dict[str, Any]], output: Path) -> None:
    tile_width, tile_height = 360, 300
    image_height = 240
    tiles: list[np.ndarray] = []
    for row in rows:
        image = cv2.imread(str(row["full_image"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(row["full_mask"]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or not np.any(mask > 0):
            raise RuntimeError(f"Could not render selected mask for {row['physical_berry_id']}")
        ys, xs = np.nonzero(mask > 0)
        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1
        pad = max(right - left, bottom - top)
        left = max(0, left - pad)
        right = min(image.shape[1], right + pad)
        top = max(0, top - pad)
        bottom = min(image.shape[0], bottom + pad)
        crop = image[top:bottom, left:right].copy()
        crop_mask = mask[top:bottom, left:right] > 0
        green = np.zeros_like(crop)
        green[:, :] = (60, 220, 120)
        crop[crop_mask] = cv2.addWeighted(
            crop[crop_mask], 0.45, green[crop_mask], 0.55, 0
        )
        tile = np.full((tile_height, tile_width, 3), 245, dtype=np.uint8)
        tile[:image_height] = letterbox(crop, tile_width, image_height)
        cv2.putText(
            tile,
            str(row["physical_berry_id"]),
            (8, 262),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
        description = (
            f"actual {row['recorded_weight_g']:.1f}g | "
            f"pred {row['predicted_weight_g']:.1f}g | "
            f"err {row['signed_weight_error_g']:+.1f}g"
        )
        cv2.putText(
            tile,
            description,
            (8, 287),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    columns = 4
    rows_needed = math.ceil(len(tiles) / columns)
    blank = np.full((tile_height, tile_width, 3), 245, dtype=np.uint8)
    while len(tiles) < columns * rows_needed:
        tiles.append(blank.copy())
    grid_rows = [
        np.concatenate(tiles[index : index + columns], axis=1)
        for index in range(0, len(tiles), columns)
    ]
    grid = np.concatenate(grid_rows, axis=0)
    if not cv2.imwrite(str(output), grid):
        raise RuntimeError(f"Could not write audit image: {output}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    feature_path = Path(args.features_csv).resolve()
    measurement_path = Path(args.measurements_csv).resolve()
    model_path = Path(args.model_json).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output must be empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    features = {row["physical_berry_id"]: row for row in read_csv(feature_path)}
    measurements = {
        row["physical_berry_id"]: float(row["recorded_weight_g"])
        for row in read_csv(measurement_path)
    }
    if set(features) != set(measurements):
        raise RuntimeError(
            f"Feature/measurement IDs differ: features={sorted(features)}, "
            f"measurements={sorted(measurements)}"
        )
    if len(features) != args.expected_berry_count:
        raise RuntimeError(
            f"Expected {args.expected_berry_count} berries, found {len(features)}"
        )

    model = json.loads(model_path.read_text(encoding="utf-8"))
    coefficients = {key: float(value) for key, value in model["raw_coefficients"].items()}
    rows: list[dict[str, Any]] = []
    for berry_id in sorted(features):
        feature = features[berry_id]
        x = float(feature["sam2_mask_area_px"])
        y = float(feature["median_masked_depth_pro_m"])
        predicted = direct_weight(x, y, coefficients)
        actual = measurements[berry_id]
        residual = predicted - actual
        if not np.isfinite(predicted):
            raise RuntimeError(f"Non-finite prediction for {berry_id}")
        rows.append(
            {
                "physical_berry_id": berry_id,
                "selected_frame_index": int(feature["selected_frame_index"]),
                "sam2_mask_area_px": int(x),
                "median_masked_depth_pro_m": y,
                "recorded_weight_g": actual,
                "predicted_weight_g": predicted,
                "signed_weight_error_g": residual,
                "absolute_weight_error_g": abs(residual),
                "squared_weight_error_g2": residual**2,
                "huber_loss_delta_5g": huber_value(residual),
                "full_image": feature["full_image"],
                "full_mask": feature["full_mask"],
                "depth_map": feature["depth_map"],
                "depth_preview": feature["depth_preview"],
            }
        )

    residuals = np.asarray([row["signed_weight_error_g"] for row in rows])
    actual = np.asarray([row["recorded_weight_g"] for row in rows])
    predicted = np.asarray([row["predicted_weight_g"] for row in rows])
    total_variation = float(np.sum(np.square(actual - np.mean(actual))))
    metrics = {
        "evaluation_role": "held_out_development_set_no_model_refitting",
        "candidate_id": "direct_sam2_area_depthpro_huber_weight_0001",
        "model": model["model"],
        "equation": model["equation"],
        "raw_coefficients": coefficients,
        "berry_count": len(rows),
        "huber_delta_g": HUBER_DELTA_G,
        "mean_huber_loss": float(np.mean([huber_value(value) for value in residuals])),
        "mean_signed_error_g": float(np.mean(residuals)),
        "mae_g": float(np.mean(np.abs(residuals))),
        "mse_g2": float(np.mean(np.square(residuals))),
        "rmse_g": float(np.sqrt(np.mean(np.square(residuals)))),
        "maximum_absolute_error_g": float(np.max(np.abs(residuals))),
        "r2": (
            float(1.0 - np.sum(np.square(predicted - actual)) / total_variation)
            if total_variation > 0
            else None
        ),
        "features_csv": str(feature_path),
        "measurements_csv": str(measurement_path),
        "frozen_model_json": str(model_path),
    }
    write_csv(output_root / "direct_weight_predictions.csv", rows)
    render_audit(rows, output_root / "direct_selected_view_audit.png")
    (output_root / "direct_performance_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, required=True)
    parser.add_argument("--measurements-csv", type=Path, required=True)
    parser.add_argument("--model-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-berry-count", type=int, default=14)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))

