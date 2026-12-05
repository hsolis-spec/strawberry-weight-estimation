"""Apply the three frozen VGGT affine weight models to the Danone pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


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
    repairs = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.repair_csv).resolve())
    }
    frozen = json.loads(
        Path(args.candidates_json).resolve().read_text(encoding="utf-8")
    )["candidates"]
    candidates = [
        row
        for row in frozen
        if row.get("calibration_model") == "affine"
        and str(row.get("family", "")).startswith("vggt_voxel")
    ]

    berry_ids = {f"B{index:02d}" for index in range(1, 11)}
    if len(mapping) != 10 or {row["physical_berry_id"] for row in mapping} != berry_ids:
        raise RuntimeError("Mapping must cover exactly B01 through B10")
    if set(repairs) != berry_ids:
        raise RuntimeError("VGGT repair output must cover exactly B01 through B10")
    if len(candidates) != 3:
        raise RuntimeError(f"Expected three frozen VGGT affine candidates, found {len(candidates)}")

    predictions: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_id = candidate["candidate_id"]
        native_column = candidate["native_volume_column"]
        candidate_weights: list[float] = []
        for mapped in mapping:
            berry_id = mapped["physical_berry_id"]
            raw_native = repairs[berry_id].get(native_column, "")
            if not raw_native:
                raise RuntimeError(f"Missing {native_column} for {berry_id}")
            native_volume = float(raw_native)
            predicted_volume_ml = (
                float(candidate["slope"]) * native_volume
                + float(candidate["intercept_ml"])
            )
            predicted_weight_g = predicted_volume_ml * float(
                candidate["density_g_per_ml"]
            )
            candidate_weights.append(predicted_weight_g)
            predictions.append(
                {
                    "pilot_berry_id": berry_id,
                    "source_item_id": mapped["source_item_id"],
                    "video_id": mapped["video_id"],
                    "track_id": int(mapped["track_id"]),
                    "candidate_id": candidate_id,
                    "model_family": candidate["family"],
                    "native_volume_column": native_column,
                    "native_volume_proxy": native_volume,
                    "affine_slope": float(candidate["slope"]),
                    "affine_intercept_ml": float(candidate["intercept_ml"]),
                    "density_g_per_ml": float(candidate["density_g_per_ml"]),
                    "predicted_volume_ml": predicted_volume_ml,
                    "predicted_weight_g": predicted_weight_g,
                    "calibration_policy": "frozen_no_danone_refitting",
                }
            )
        summaries.append(
            {
                "candidate_id": candidate_id,
                "model_family": candidate["family"],
                "berry_count": len(candidate_weights),
                "mean_predicted_weight_g": sum(candidate_weights)
                / len(candidate_weights),
                "minimum_predicted_weight_g": min(candidate_weights),
                "maximum_predicted_weight_g": max(candidate_weights),
                "below_0_g_count": sum(value < 0 for value in candidate_weights),
                "above_65_g_count": sum(value > 65 for value in candidate_weights),
            }
        )

    predictions.sort(
        key=lambda row: (int(row["pilot_berry_id"][1:]), row["candidate_id"])
    )
    output_root = Path(args.output_root).resolve()
    predictions_path = output_root / "danone_10berry_vggt_affine_predictions.csv"
    summary_path = output_root / "danone_10berry_vggt_affine_summary.csv"
    write_csv(predictions_path, predictions)
    write_csv(summary_path, summaries)
    result = {
        "status": "complete",
        "candidate_refitting_performed": False,
        "berry_count": 10,
        "candidate_count": 3,
        "prediction_count": len(predictions),
        "predictions_csv": str(predictions_path),
        "summary_csv": str(summary_path),
        "candidate_summaries": summaries,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "DANONE_VGGT_PILOT_SUCCESS.json").write_text(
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
