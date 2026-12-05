"""Apply four frozen weight candidates and plot the 10-berry Danone pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DISPLAY_NAMES = {
    "cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04": (
        "Blue House red-contour + Depth Pro"
    ),
    "cat3_vggt_voxel096_affine__density02": "VGGT voxel-96 affine",
    "cat3_vggt_voxel128_affine__density04": "VGGT voxel-128 affine",
    "cat3_vggt_voxel160_affine__density04": "VGGT voxel-160 affine",
}
COLORS = {
    "cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04": "#e69f00",
    "cat3_vggt_voxel096_affine__density02": "#56b4e9",
    "cat3_vggt_voxel128_affine__density04": "#0072b2",
    "cat3_vggt_voxel160_affine__density04": "#cc79a7",
}
OFFSETS = (-0.21, -0.07, 0.07, 0.21)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def apply_affine(candidate: dict[str, Any], native_volume: float) -> tuple[float, float]:
    volume_ml = float(candidate["slope"]) * native_volume + float(
        candidate["intercept_ml"]
    )
    weight_g = volume_ml * float(candidate["density_g_per_ml"])
    return volume_ml, weight_g


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_root = Path(args.input_root).resolve()
    deterministic_root = Path(args.deterministic_root).resolve()
    repair_csv = Path(args.repair_csv).resolve()
    candidates_path = Path(args.candidates_json).resolve()
    output_root = Path(args.output_root).resolve()

    mapping = read_csv(input_root / "mapping.csv")
    if len(mapping) != 10:
        raise RuntimeError(f"Expected 10 pilot berries, found {len(mapping)}")
    mapping_by_key = {
        (row["video_id"], int(row["track_id"])): row for row in mapping
    }
    if len(mapping_by_key) != 10:
        raise RuntimeError("Danone mapping keys are not unique")

    frozen = json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"]
    by_id = {row["candidate_id"]: row for row in frozen}
    if set(by_id) != set(DISPLAY_NAMES):
        raise RuntimeError(f"Unexpected frozen candidates: {sorted(by_id)}")

    deterministic_rows: list[dict[str, str]] = []
    for path in sorted(deterministic_root.glob("*/track_estimates_selected_aggregation.csv")):
        deterministic_rows.extend(read_csv(path))
    if len(deterministic_rows) != 10:
        raise RuntimeError(
            f"Expected 10 deterministic track predictions, found {len(deterministic_rows)}"
        )

    prediction_rows: list[dict[str, Any]] = []
    deterministic_id = (
        "cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04"
    )
    for row in deterministic_rows:
        key = (row["video_id"], int(row["track_id"]))
        mapped = mapping_by_key.get(key)
        if mapped is None:
            raise RuntimeError(f"Unmapped deterministic prediction: {key}")
        weight = float(row["estimated_weight_g"])
        prediction_rows.append(
            {
                "pilot_berry_id": mapped["physical_berry_id"],
                "source_item_id": mapped["source_item_id"],
                "video_id": mapped["video_id"],
                "track_id": int(mapped["track_id"]),
                "candidate_id": deterministic_id,
                "candidate_display_name": DISPLAY_NAMES[deterministic_id],
                "model_family": by_id[deterministic_id]["family"],
                "native_volume_proxy": "",
                "predicted_volume_ml": float(row["estimated_volume_cm3"]),
                "predicted_weight_g": weight,
                "weight_below_0_g": weight < 0,
                "weight_above_65_g": weight > 65,
                "weight_in_0_65_g_range": 0 <= weight <= 65,
                "calibration_policy": "frozen_no_danone_refitting",
            }
        )

    repair_rows = {row["physical_berry_id"]: row for row in read_csv(repair_csv)}
    if set(repair_rows) != {row["physical_berry_id"] for row in mapping}:
        raise RuntimeError("VGGT repair output does not cover exactly B01 through B10")
    for candidate in frozen[1:]:
        candidate_id = candidate["candidate_id"]
        native_column = candidate["native_volume_column"]
        for mapped in mapping:
            berry_id = mapped["physical_berry_id"]
            raw_value = repair_rows[berry_id].get(native_column, "")
            if raw_value == "":
                raise RuntimeError(f"Missing {native_column} for {berry_id}")
            native = float(raw_value)
            volume, weight = apply_affine(candidate, native)
            prediction_rows.append(
                {
                    "pilot_berry_id": berry_id,
                    "source_item_id": mapped["source_item_id"],
                    "video_id": mapped["video_id"],
                    "track_id": int(mapped["track_id"]),
                    "candidate_id": candidate_id,
                    "candidate_display_name": DISPLAY_NAMES[candidate_id],
                    "model_family": candidate["family"],
                    "native_volume_proxy": native,
                    "predicted_volume_ml": volume,
                    "predicted_weight_g": weight,
                    "weight_below_0_g": weight < 0,
                    "weight_above_65_g": weight > 65,
                    "weight_in_0_65_g_range": 0 <= weight <= 65,
                    "calibration_policy": "frozen_no_danone_refitting",
                }
            )

    expected = {
        (f"B{index:02d}", candidate_id)
        for index in range(1, 11)
        for candidate_id in DISPLAY_NAMES
    }
    actual = {(row["pilot_berry_id"], row["candidate_id"]) for row in prediction_rows}
    if actual != expected or len(prediction_rows) != 40:
        raise RuntimeError("Final prediction grid is not complete and unique")
    prediction_rows.sort(
        key=lambda row: (int(row["pilot_berry_id"][1:]), list(DISPLAY_NAMES).index(row["candidate_id"]))
    )

    output_root.mkdir(parents=True, exist_ok=True)
    predictions_path = output_root / "danone_10berry_four_candidate_predictions.csv"
    write_csv(predictions_path, prediction_rows)

    fig, axis = plt.subplots(figsize=(14, 7.5))
    for candidate_index, (candidate_id, name) in enumerate(DISPLAY_NAMES.items()):
        rows = [row for row in prediction_rows if row["candidate_id"] == candidate_id]
        x = [int(row["pilot_berry_id"][1:]) + OFFSETS[candidate_index] for row in rows]
        y = [float(row["predicted_weight_g"]) for row in rows]
        axis.scatter(
            x,
            y,
            s=80,
            color=COLORS[candidate_id],
            edgecolor="white",
            linewidth=0.7,
            label=name,
            zorder=3,
        )
    axis.axhline(0, color="#666666", linewidth=1, linestyle=":")
    axis.axhline(65, color="#8b0000", linewidth=1.4, linestyle="--", label="0-65 g limits")
    axis.set_xticks(range(1, 11), [f"B{index:02d}" for index in range(1, 11)])
    axis.set_xlim(0.5, 10.5)
    axis.set_xlabel("Randomly selected Danone ground-truth berry")
    axis.set_ylabel("Frozen-model predicted weight (g)")
    axis.set_title("Danone Pilot: Four Frozen Weight Labelers Across 10 Berries", fontweight="bold")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    fig.tight_layout()
    chart_path = output_root / "danone_10berry_four_candidate_weight_comparison.png"
    fig.savefig(chart_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    by_candidate = {}
    for candidate_id in DISPLAY_NAMES:
        rows = [row for row in prediction_rows if row["candidate_id"] == candidate_id]
        weights = [float(row["predicted_weight_g"]) for row in rows]
        by_candidate[candidate_id] = {
            "minimum_weight_g": min(weights),
            "maximum_weight_g": max(weights),
            "below_0_g_count": sum(value < 0 for value in weights),
            "above_65_g_count": sum(value > 65 for value in weights),
        }
    summary = {
        "status": "complete",
        "candidate_refitting_performed": False,
        "berry_count": 10,
        "candidate_count": 4,
        "prediction_count": 40,
        "predictions_csv": str(predictions_path),
        "comparison_chart": str(chart_path),
        "candidate_range_summary": by_candidate,
    }
    (output_root / "DANONE_PILOT_SUCCESS.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--deterministic-root", required=True)
    parser.add_argument("--repair-csv", required=True)
    parser.add_argument("--candidates-json", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
