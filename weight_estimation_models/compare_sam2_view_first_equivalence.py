#!/usr/bin/env python3
"""Compare masks and frozen VGGT weights between two prepared input roots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def manifests(root: Path) -> dict[str, dict[str, Any]]:
    return {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "berries").glob("*/manifest.json"))
    }


def predictions(path: Path) -> dict[tuple[str, str], float]:
    return {
        (row["pilot_berry_id"], row["candidate_id"]): float(row["predicted_weight_g"])
        for row in read_csv(path)
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    old_root = Path(args.old_input_root).resolve()
    new_root = Path(args.new_input_root).resolve()
    output_root = Path(args.output_root).resolve()
    old_manifests = manifests(old_root)
    new_manifests = manifests(new_root)
    if set(old_manifests) != set(new_manifests):
        raise RuntimeError("Old and new prepared roots contain different berries")

    mask_rows: list[dict[str, Any]] = []
    for berry_id in sorted(old_manifests):
        old_views = {int(row["frame_index"]): row for row in old_manifests[berry_id]["views"]}
        new_views = {int(row["frame_index"]): row for row in new_manifests[berry_id]["views"]}
        if set(old_views) != set(new_views):
            raise RuntimeError(f"Selected frames changed for {berry_id}")
        for frame_index in sorted(old_views):
            old = cv2.imread(str(old_root / old_views[frame_index]["full_mask"]), cv2.IMREAD_GRAYSCALE) > 127
            new = cv2.imread(str(new_root / new_views[frame_index]["full_mask"]), cv2.IMREAD_GRAYSCALE) > 127
            intersection = int(np.logical_and(old, new).sum())
            union = int(np.logical_or(old, new).sum())
            old_area = int(old.sum())
            new_area = int(new.sum())
            mask_rows.append(
                {
                    "physical_berry_id": berry_id,
                    "frame_index": frame_index,
                    "old_mask_area_px": old_area,
                    "new_mask_area_px": new_area,
                    "mask_iou": intersection / union if union else 1.0,
                    "dice": 2 * intersection / (old_area + new_area) if old_area + new_area else 1.0,
                    "new_to_old_area_ratio": new_area / old_area if old_area else None,
                }
            )

    old_predictions = predictions(Path(args.old_predictions_csv).resolve())
    new_predictions = predictions(Path(args.new_predictions_csv).resolve())
    if set(old_predictions) != set(new_predictions):
        raise RuntimeError("Old and new prediction tables do not cover the same berry/candidate pairs")
    weight_rows: list[dict[str, Any]] = []
    for key in sorted(old_predictions):
        old_weight = old_predictions[key]
        new_weight = new_predictions[key]
        weight_rows.append(
            {
                "physical_berry_id": key[0],
                "candidate_id": key[1],
                "old_weight_g": old_weight,
                "new_weight_g": new_weight,
                "signed_difference_g": new_weight - old_weight,
                "absolute_difference_g": abs(new_weight - old_weight),
                "absolute_percent_difference": abs(new_weight - old_weight) / abs(old_weight) * 100 if old_weight else None,
                "comparison_level": "frozen_candidate",
            }
        )

    for berry_id in sorted(old_manifests):
        old_values = [
            value for (current_berry, _), value in old_predictions.items()
            if current_berry == berry_id
        ]
        new_values = [
            value for (current_berry, _), value in new_predictions.items()
            if current_berry == berry_id
        ]
        old_weight = float(np.mean(old_values))
        new_weight = float(np.mean(new_values))
        weight_rows.append(
            {
                "physical_berry_id": berry_id,
                "candidate_id": "mean_vggt_voxel096_128_160_affine",
                "old_weight_g": old_weight,
                "new_weight_g": new_weight,
                "signed_difference_g": new_weight - old_weight,
                "absolute_difference_g": abs(new_weight - old_weight),
                "absolute_percent_difference": abs(new_weight - old_weight) / abs(old_weight) * 100 if old_weight else None,
                "comparison_level": "three_model_average",
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "mask_comparison.csv", mask_rows)
    write_csv(output_root / "weight_comparison.csv", weight_rows)
    mask_ious = np.asarray([row["mask_iou"] for row in mask_rows], dtype=float)
    average_rows = [row for row in weight_rows if row["comparison_level"] == "three_model_average"]
    weight_differences = np.asarray([row["absolute_difference_g"] for row in average_rows], dtype=float)
    weight_percent = np.asarray([row["absolute_percent_difference"] for row in average_rows], dtype=float)
    summary = {
        "berry_count": len(old_manifests),
        "view_count": len(mask_rows),
        "mean_mask_iou": float(mask_ious.mean()),
        "median_mask_iou": float(np.median(mask_ious)),
        "minimum_mask_iou": float(mask_ious.min()),
        "weight_acceptance_level": "three_model_average_per_berry",
        "mean_absolute_weight_difference_g": float(weight_differences.mean()),
        "maximum_absolute_weight_difference_g": float(weight_differences.max()),
        "mean_absolute_weight_percent_difference": float(weight_percent.mean()),
        "maximum_absolute_weight_percent_difference": float(weight_percent.max()),
        "acceptance_criteria": {
            "mean_mask_iou_at_least": 0.80,
            "median_mask_iou_at_least": 0.85,
            "mean_absolute_weight_difference_g_at_most": 2.0,
            "maximum_absolute_weight_percent_difference_at_most": 10.0
        }
    }
    summary["accepted"] = bool(
        summary["mean_mask_iou"] >= 0.80
        and summary["median_mask_iou"] >= 0.85
        and summary["mean_absolute_weight_difference_g"] <= 2.0
        and summary["maximum_absolute_weight_percent_difference"] <= 10.0
    )
    (output_root / "equivalence_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-input-root", required=True)
    parser.add_argument("--new-input-root", required=True)
    parser.add_argument("--old-predictions-csv", required=True)
    parser.add_argument("--new-predictions-csv", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
