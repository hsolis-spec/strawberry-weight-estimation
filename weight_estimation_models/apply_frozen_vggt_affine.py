#!/usr/bin/env python3
"""Apply selected frozen VGGT affine candidates to any repair summary."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_IDS = (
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
    repairs = read_csv(Path(args.repair_csv).resolve())
    frozen = json.loads(Path(args.candidates_json).resolve().read_text(encoding="utf-8"))
    candidates_by_id = {row["candidate_id"]: row for row in frozen["candidates"]}
    candidates = [candidates_by_id[value] for value in args.candidate_ids]
    rows: list[dict[str, Any]] = []
    for repair in repairs:
        berry_id = repair["physical_berry_id"]
        for candidate in candidates:
            native_column = candidate["native_volume_column"]
            native = float(repair[native_column])
            volume_ml = float(candidate["slope"]) * native + float(candidate["intercept_ml"])
            weight_g = volume_ml * float(candidate["density_g_per_ml"])
            rows.append(
                {
                    "pilot_berry_id": berry_id,
                    "candidate_id": candidate["candidate_id"],
                    "model_family": candidate["family"],
                    "native_volume_column": native_column,
                    "native_volume_proxy": native,
                    "affine_slope": candidate["slope"],
                    "affine_intercept_ml": candidate["intercept_ml"],
                    "density_g_per_ml": candidate["density_g_per_ml"],
                    "predicted_volume_ml": volume_ml,
                    "predicted_weight_g": weight_g,
                    "calibration_policy": "frozen_no_refitting",
                }
            )
    output = Path(args.output_csv).resolve()
    write_csv(output, rows)
    return {
        "berry_count": len(repairs),
        "candidate_count": len(candidates),
        "prediction_count": len(rows),
        "output_csv": str(output),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-csv", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--candidate-ids", nargs="+", default=list(DEFAULT_IDS))
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
