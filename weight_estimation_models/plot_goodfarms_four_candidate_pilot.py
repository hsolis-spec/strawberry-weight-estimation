#!/usr/bin/env python3
"""Combine GoodFarms pilot predictions and render the four-candidate dot plot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DIRECT_ID = "cat5_direct_sam2_area_depthpro_huber_weight"
DISPLAY_NAMES = {
    "cat3_vggt_voxel096_affine__density02": "VGGT voxel-96 affine",
    "cat3_vggt_voxel128_affine__density04": "VGGT voxel-128 affine",
    "cat3_vggt_voxel160_affine__density04": "VGGT voxel-160 affine",
    DIRECT_ID: "Direct SAM2 + Depth Pro",
}
COLORS = {
    "cat3_vggt_voxel096_affine__density02": "#56b4e9",
    "cat3_vggt_voxel128_affine__density04": "#0072b2",
    "cat3_vggt_voxel160_affine__density04": "#cc79a7",
    DIRECT_ID: "#222222",
}
OFFSETS = (-0.21, -0.07, 0.07, 0.21)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    vggt_rows = read_csv(Path(args.vggt_predictions).resolve())
    direct_rows = read_csv(Path(args.direct_predictions).resolve())
    rows: list[dict[str, Any]] = []
    for row in vggt_rows:
        rows.append(dict(row))
    for row in direct_rows:
        rows.append(
            {
                "pilot_berry_id": row["physical_berry_id"],
                "video_id": row["video_id"],
                "track_id": row["track_ids"],
                "track_label": "",
                "candidate_id": DIRECT_ID,
                "model_family": "direct_sam2_area_depthpro_huber_weight",
                "predicted_weight_g": row["predicted_weight_g"],
                "weight_below_0_g": row["below_0_g"],
                "weight_above_65_g": row["above_65_g"],
                "calibration_policy": "frozen_no_goodfarms_refitting",
            }
        )
    expected = {
        (f"GF{index:02d}", candidate_id)
        for index in range(1, 11)
        for candidate_id in DISPLAY_NAMES
    }
    actual = {(row["pilot_berry_id"], row["candidate_id"]) for row in rows}
    if len(rows) != 40 or actual != expected:
        raise RuntimeError(
            f"Incomplete prediction grid: rows={len(rows)}, missing={sorted(expected - actual)}"
        )
    rows.sort(
        key=lambda row: (
            int(row["pilot_berry_id"][2:]),
            list(DISPLAY_NAMES).index(row["candidate_id"]),
        )
    )

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    combined_path = output_root / "goodfarms_10berry_four_candidate_predictions.csv"
    write_csv(combined_path, rows)

    fig, axis = plt.subplots(figsize=(14, 7.5))
    for candidate_index, (candidate_id, display_name) in enumerate(DISPLAY_NAMES.items()):
        current = [row for row in rows if row["candidate_id"] == candidate_id]
        x = [int(row["pilot_berry_id"][2:]) + OFFSETS[candidate_index] for row in current]
        y = [float(row["predicted_weight_g"]) for row in current]
        axis.scatter(
            x,
            y,
            s=80,
            color=COLORS[candidate_id],
            edgecolor="white",
            linewidth=0.7,
            label=display_name,
            zorder=3,
        )
    axis.axhline(0, color="#666666", linewidth=1, linestyle=":")
    axis.axhline(65, color="#8b0000", linewidth=1.4, linestyle="--", label="0-65 g limits")
    axis.set_xticks(range(1, 11), [f"GF{index:02d}" for index in range(1, 11)])
    axis.set_xlim(0.5, 10.5)
    axis.set_xlabel("Randomly selected GoodFarms track")
    axis.set_ylabel("Frozen-model predicted weight (g)")
    axis.set_title(
        "GoodFarms Pilot: Four Frozen Weight Labelers Across 10 Tracks",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    fig.tight_layout()
    plot_path = output_root / "goodfarms_10berry_four_candidate_weight_comparison.png"
    fig.savefig(plot_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    ranges: dict[str, dict[str, Any]] = {}
    for candidate_id in DISPLAY_NAMES:
        weights = [
            float(row["predicted_weight_g"])
            for row in rows
            if row["candidate_id"] == candidate_id
        ]
        ranges[candidate_id] = {
            "minimum_weight_g": min(weights),
            "mean_weight_g": sum(weights) / len(weights),
            "maximum_weight_g": max(weights),
            "below_0_g_count": sum(value < 0 for value in weights),
            "above_65_g_count": sum(value > 65 for value in weights),
        }
    result = {
        "status": "complete",
        "candidate_refitting_performed": False,
        "berry_count": 10,
        "candidate_count": 4,
        "prediction_count": 40,
        "predictions_csv": str(combined_path),
        "comparison_plot": str(plot_path),
        "candidate_range_summary": ranges,
    }
    (output_root / "GOODFARMS_PILOT_SUCCESS.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vggt-predictions", required=True)
    parser.add_argument("--direct-predictions", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
