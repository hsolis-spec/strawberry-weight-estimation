"""Aggregate per-frame strawberry size/weight estimates into one row per track."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


NUMERIC_SUMMARY_COLUMNS = [
    "confidence",
    "width_px",
    "height_px",
    "relative_area_px2",
    "relative_volume_index",
    "estimated_volume_cm3",
    "estimated_weight_g",
]


def aggregate_track_estimates(input_csv: Path, output_csv: Path) -> None:
    df = pd.read_csv(input_csv)
    if "track_id" not in df.columns:
        raise SystemExit("Input CSV must include a track_id column.")

    aggregations = {
        "frame_index": ["min", "max", "count"] if "frame_index" in df.columns else ["count"],
    }
    for column in NUMERIC_SUMMARY_COLUMNS:
        if column in df.columns:
            aggregations[column] = ["mean", "median", "max"]

    summary = df.groupby("track_id").agg(aggregations)
    summary.columns = ["_".join(part for part in column if part) for column in summary.columns]
    summary = summary.reset_index()
    summary = summary.rename(
        columns={
            "frame_index_min": "first_frame_index",
            "frame_index_max": "last_frame_index",
            "frame_index_count": "num_observations",
        }
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_csv, index=False)
    print(f"Saved {len(summary)} track-level estimates to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate per-frame estimates by strawberry track.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", default="runs/weight_estimation/weight_estimates/track_weight_summary.csv")
    args = parser.parse_args()
    aggregate_track_estimates(Path(args.input_csv), Path(args.output_csv))


if __name__ == "__main__":
    main()

