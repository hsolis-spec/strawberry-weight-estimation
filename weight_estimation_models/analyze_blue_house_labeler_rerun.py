"""Compare the two frozen Blue House pseudo-labeler runs at track level."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib.pyplot as plt


def read_weights(path: Path) -> dict[tuple[str, str], float]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    return {
        (row["video_id"], row["track_label"]): float(row["estimated_weight_g"])
        for row in rows
    }


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize(values: list[float]) -> dict[str, float | int]:
    q1 = percentile(values, 0.25)
    q3 = percentile(values, 0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    return {
        "track_count": len(values),
        "minimum_g": min(values),
        "q1_g": q1,
        "median_g": median(values),
        "mean_g": mean(values),
        "q3_g": q3,
        "maximum_g": max(values),
        "standard_deviation_g": stdev(values),
        "below_0g_count": sum(value < 0 for value in values),
        "within_0_65g_count": sum(0 <= value <= 65 for value in values),
        "above_65g_count": sum(value > 65 for value in values),
        "tukey_outlier_count": sum(
            value < lower_fence or value > upper_fence for value in values
        ),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    original = read_weights(args.original_csv)
    rerun = read_weights(args.rerun_csv)
    if set(original) != set(rerun):
        raise ValueError("The two runs do not contain identical track keys")

    args.output_root.mkdir(parents=True, exist_ok=True)
    labels = ["Original depth-multiplier", "Alpha+density rerun"]
    original_values = list(original.values())
    rerun_values = list(rerun.values())

    summary_rows = []
    for run_name, values in zip(labels, (original_values, rerun_values), strict=True):
        summary_rows.append({"run": run_name, "video_id": "ALL", **summarize(values)})
        for video_id in sorted({key[0] for key in original}):
            video_values = [value for (video, _), value in (
                original.items() if run_name == labels[0] else rerun.items()
            ) if video == video_id]
            summary_rows.append(
                {"run": run_name, "video_id": video_id, **summarize(video_values)}
            )
    write_csv(args.output_root / "distribution_summary.csv", summary_rows)

    paired_rows = []
    for key in sorted(original):
        paired_rows.append(
            {
                "video_id": key[0],
                "track_label": key[1],
                "original_weight_g": original[key],
                "alpha_density_weight_g": rerun[key],
                "alpha_density_minus_original_g": rerun[key] - original[key],
                "alpha_density_within_0_65g": 0 <= rerun[key] <= 65,
            }
        )
    write_csv(args.output_root / "paired_track_predictions.csv", paired_rows)

    figure, axes = plt.subplots(1, 2, figsize=(13, 6), constrained_layout=True)
    colors = ["#7c8da6", "#e59a23"]
    for axis, zoomed in zip(axes, (False, True), strict=True):
        plot = axis.boxplot(
            [original_values, rerun_values],
            tick_labels=labels,
            patch_artist=True,
            showfliers=True,
            widths=0.55,
        )
        for box, color in zip(plot["boxes"], colors, strict=True):
            box.set_facecolor(color)
            box.set_alpha(0.72)
        axis.axhline(65, color="#b42318", linestyle="--", linewidth=1.5, label="65 g limit")
        axis.set_ylabel("Predicted track weight (g)")
        axis.set_title("0-200 g detail" if zoomed else "Full prediction range")
        axis.grid(axis="y", alpha=0.25)
        if zoomed:
            axis.set_ylim(0, 200)
        axis.legend(loc="upper left")
    figure.suptitle(
        "Blue House Frozen Pseudo-Labeler Comparison (219 Tracks)",
        fontsize=16,
        fontweight="bold",
    )
    figure.savefig(args.output_root / "blue_house_labeler_distribution_comparison.png", dpi=200)
    plt.close(figure)

    metadata = {
        "status": "complete",
        "track_count": len(original),
        "original_csv": str(args.original_csv.resolve()),
        "rerun_csv": str(args.rerun_csv.resolve()),
        "outputs": [
            "distribution_summary.csv",
            "paired_track_predictions.csv",
            "blue_house_labeler_distribution_comparison.png",
        ],
    }
    (args.output_root / "analysis_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-csv", type=Path, required=True)
    parser.add_argument("--rerun-csv", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
