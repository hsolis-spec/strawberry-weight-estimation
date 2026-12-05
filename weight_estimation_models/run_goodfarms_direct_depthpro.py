#!/usr/bin/env python3
"""Run Depth Pro on ten staged GoodFarms views and apply the frozen direct model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from weight_estimation_models.run_depth_pro_on_tracked_strawberry_masks import (
    load_depth_pro_model,
    resolve_device,
    run_depth_pro_for_frame,
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def predict_weight(x: float, y: float, coefficients: dict[str, float]) -> float:
    return (
        coefficients["a"] * x**2
        + coefficients["b"] * x
        + coefficients["c"] * y**2
        + coefficients["d"] * y
        + coefficients["e"] * x * y
        + coefficients["f"]
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_root = Path(args.input_root).resolve()
    selected_path = input_root / "selected_views.csv"
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_csv = output_root / "direct_weight_predictions.csv"
    selected = read_csv(selected_path)
    if len(selected) != args.expected_berry_count:
        raise RuntimeError(
            f"Expected {args.expected_berry_count} selected views, found {len(selected)}"
        )

    model_payload = json.loads(Path(args.model_json).resolve().read_text(encoding="utf-8"))
    coefficients = {
        key: float(value) for key, value in model_payload["raw_coefficients"].items()
    }
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and output_csv.is_file():
        completed = {row["physical_berry_id"]: dict(row) for row in read_csv(output_csv)}
        unexpected = set(completed) - {row["physical_berry_id"] for row in selected}
        if unexpected:
            raise RuntimeError(f"Resume output contains unexpected berries: {sorted(unexpected)}")

    remaining = [row for row in selected if row["physical_berry_id"] not in completed]
    if remaining:
        device = resolve_device(args.device)
        print(f"Loading Depth Pro once on {device}", flush=True)
        model, transform = load_depth_pro_model(Path(args.checkpoint).resolve(), device)
    else:
        device = "not_loaded_all_rows_checkpointed"
        model = transform = None

    rows_by_id = dict(completed)
    for index, selected_row in enumerate(remaining, start=1):
        berry_id = selected_row["physical_berry_id"]
        image_path = input_root / selected_row["image_path"]
        mask_path = input_root / selected_row["mask_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise RuntimeError(f"Could not load staged image/mask for {berry_id}")
        print(f"Depth Pro {index:02d}/{len(remaining):02d}: {berry_id}", flush=True)
        depth_m, focal_px = run_depth_pro_for_frame(image, model, transform)
        if mask.shape != depth_m.shape:
            mask = cv2.resize(
                mask,
                (depth_m.shape[1], depth_m.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > 0)
        depth_values = depth_m[valid]
        if not depth_values.size:
            raise RuntimeError(f"No valid masked Depth Pro values for {berry_id}")
        x = float(selected_row["sam2_mask_area_px"])
        y = float(np.median(depth_values))
        prediction = float(predict_weight(x, y, coefficients))
        row: dict[str, Any] = {
            **selected_row,
            "valid_masked_depth_pixel_count": int(depth_values.size),
            "median_masked_depth_pro_m": y,
            "mean_masked_depth_pro_m": float(np.mean(depth_values)),
            "depth_pro_focal_length_px": "" if focal_px is None else float(focal_px),
            "candidate_id": "cat5_direct_sam2_area_depthpro_huber_weight",
            "predicted_weight_g": prediction,
            "below_0_g": prediction < 0.0,
            "above_65_g": prediction > 65.0,
        }
        rows_by_id[berry_id] = row
        ordered_checkpoint = [rows_by_id[item["physical_berry_id"]] for item in selected if item["physical_berry_id"] in rows_by_id]
        write_csv(output_csv, ordered_checkpoint)

    outputs = [rows_by_id[row["physical_berry_id"]] for row in selected]
    predictions = np.asarray([float(row["predicted_weight_g"]) for row in outputs])
    result = {
        "status": "complete",
        "candidate_id": "cat5_direct_sam2_area_depthpro_huber_weight",
        "berry_count": len(outputs),
        "model": model_payload["model"],
        "equation": model_payload["equation"],
        "raw_coefficients": coefficients,
        "selection_rule": selected[0]["selection_rule"],
        "depth_model": "apple/ml-depth-pro",
        "depth_units": "meters",
        "depth_maps_saved": False,
        "prediction_summary_g": {
            "minimum": float(np.min(predictions)),
            "mean": float(np.mean(predictions)),
            "maximum": float(np.max(predictions)),
            "below_0_count": int(np.sum(predictions < 0)),
            "above_65_count": int(np.sum(predictions > 65)),
        },
        "predictions_csv": str(output_csv),
        "device": device,
    }
    (output_root / "DIRECT_DEPTH_SUCCESS.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-json", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--expected-berry-count", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
