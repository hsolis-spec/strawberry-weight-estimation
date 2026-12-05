"""Collect per-berry SAM 3D Objects view aggregates into a calibration table."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    read_json,
    write_csv,
)


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    input_root = Path(args.input_root).resolve()
    rows: list[dict[str, Any]] = []
    for report_path in sorted(input_root.glob("*/reconstruction_report.json")):
        report = read_json(report_path)
        aggregation = report["aggregation"]
        summaries = aggregation["volume_summaries"]

        def value(field: str, statistic: str):
            return summaries[field][statistic]

        rows.append(
            {
                "model": "sam3d_objects",
                "physical_berry_id": report["physical_berry_id"],
                "input_mode": report["input_mode"],
                "view_count": aggregation["view_count"],
                "valid_watertight_view_count": aggregation[
                    "valid_watertight_view_count"
                ],
                "sam_native_volume_mean": aggregation["native_volume_mean"],
                "sam_native_volume_median": aggregation["native_volume_median"],
                "sam_native_volume_std": aggregation["native_volume_std"],
                "sam_native_volume_coefficient_of_variation": aggregation[
                    "native_volume_coefficient_of_variation"
                ],
                "sam_native_volume_trimmed_mean_20pct": value(
                    "native_volume_units_cubed", "trimmed_mean_20pct"
                ),
                "sam_layout_scaled_native_volume_mean": value(
                    "layout_scaled_native_volume_units_cubed", "mean"
                ),
                "sam_layout_scaled_native_volume_median": value(
                    "layout_scaled_native_volume_units_cubed", "median"
                ),
                "sam_layout_scaled_native_volume_trimmed_mean_20pct": value(
                    "layout_scaled_native_volume_units_cubed",
                    "trimmed_mean_20pct",
                ),
                "sam_convex_hull_native_volume_median": value(
                    "convex_hull_native_volume_units_cubed", "median"
                ),
                "sam_convex_hull_layout_scaled_native_volume_median": value(
                    "convex_hull_layout_scaled_native_volume_units_cubed", "median"
                ),
                "source_report": str(report_path),
            }
        )
    if not rows:
        raise FileNotFoundError(
            f"No */reconstruction_report.json files found below {input_root}"
        )
    write_csv(Path(args.output_csv).resolve(), rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    outputs = run(parse_args())
    print(f"Summarized {len(outputs)} SAM 3D Objects berries")
