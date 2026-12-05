#!/usr/bin/env python3
"""Apply the three frozen VGGT affine candidates to the GoodFarms pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


VGGT_IDS = (
    "cat3_vggt_voxel096_affine__density02",
    "cat3_vggt_voxel128_affine__density04",
    "cat3_vggt_voxel160_affine__density04",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    mapping = read_csv(Path(args.mapping_csv).resolve())
    if len(mapping) != 10:
        raise RuntimeError(f"Expected ten GoodFarms pilot rows, found {len(mapping)}")
    repairs = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.repair_csv).resolve())
    }
    expected_ids = {row["physical_berry_id"] for row in mapping}
    if set(repairs) != expected_ids:
        raise RuntimeError(
            f"VGGT repair coverage mismatch: expected={sorted(expected_ids)}, actual={sorted(repairs)}"
        )
    frozen = json.loads(Path(args.candidates_json).resolve().read_text(encoding="utf-8"))
    candidates_by_id = {row["candidate_id"]: row for row in frozen["candidates"]}
    candidates = [candidates_by_id[candidate_id] for candidate_id in VGGT_IDS]

    rows: list[dict[str, Any]] = []
    for mapped in mapping:
        berry_id = mapped["physical_berry_id"]
        repair = repairs[berry_id]
        for candidate in candidates:
            native_column = candidate["native_volume_column"]
            native_text = repair.get(native_column, "")
            if native_text == "":
                raise RuntimeError(f"Missing {native_column} for {berry_id}")
            native = float(native_text)
            volume_ml = (
                float(candidate["slope"]) * native
                + float(candidate["intercept_ml"])
            )
            weight_g = volume_ml * float(candidate["density_g_per_ml"])
            rows.append(
                {
                    "pilot_berry_id": berry_id,
                    "video_id": mapped["video_id"],
                    "track_id": int(mapped["track_id"]),
                    "track_label": mapped["track_label"],
                    "candidate_id": candidate["candidate_id"],
                    "model_family": candidate["family"],
                    "native_volume_column": native_column,
                    "native_volume_proxy": native,
                    "affine_slope": candidate["slope"],
                    "affine_intercept_ml": candidate["intercept_ml"],
                    "density_g_per_ml": candidate["density_g_per_ml"],
                    "predicted_volume_ml": volume_ml,
                    "predicted_weight_g": weight_g,
                    "weight_below_0_g": weight_g < 0,
                    "weight_above_65_g": weight_g > 65,
                    "calibration_policy": "frozen_no_goodfarms_refitting",
                }
            )
    if len(rows) != 30:
        raise RuntimeError(f"Expected 30 VGGT predictions, found {len(rows)}")

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    predictions_path = output_root / "goodfarms_10berry_vggt_affine_predictions.csv"
    write_csv(predictions_path, rows)

    summaries: list[dict[str, Any]] = []
    for candidate in candidates:
        current = [
            float(row["predicted_weight_g"])
            for row in rows
            if row["candidate_id"] == candidate["candidate_id"]
        ]
        summaries.append(
            {
                "candidate_id": candidate["candidate_id"],
                "model_family": candidate["family"],
                "berry_count": len(current),
                "mean_predicted_weight_g": sum(current) / len(current),
                "minimum_predicted_weight_g": min(current),
                "maximum_predicted_weight_g": max(current),
                "below_0_g_count": sum(value < 0 for value in current),
                "above_65_g_count": sum(value > 65 for value in current),
            }
        )
    summary_path = output_root / "goodfarms_10berry_vggt_affine_summary.csv"
    write_csv(summary_path, summaries)
    result = {
        "status": "complete",
        "candidate_refitting_performed": False,
        "berry_count": 10,
        "candidate_count": 3,
        "prediction_count": 30,
        "predictions_csv": str(predictions_path),
        "summary_csv": str(summary_path),
    }
    (output_root / "GOODFARMS_VGGT_SUCCESS.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-csv", required=True)
    parser.add_argument("--repair-csv", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
