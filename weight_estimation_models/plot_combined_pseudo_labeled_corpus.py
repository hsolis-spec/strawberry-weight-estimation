"""Combine the finalized pseudo-label exports and plot weights by source corpus."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from statistics import fmean, median

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


SOURCE_SPECS = (
    {
        "display_name": "GoodFarms",
        "source_bucket": "goodfarms",
        "weight_column": "pseudo_weight_g",
        "sample_column": "physical_berry_id",
        "model_column": "pseudo_label_model",
        "path": Path(
            "reports/goodfarms_pseudo_label_corpus_nov24/"
            "final_vggt_pseudolabels/labels/training_ready_track_pseudo_labels.csv"
        ),
    },
    {
        "display_name": "Danone",
        "source_bucket": "danone",
        "weight_column": "target_weight_g",
        "sample_column": "sample_id",
        "model_column": "candidate_id",
        "path": Path(
            "reports/danone_weight_pseudo_label_corpus_nov28/"
            "training_export/training_ready_track_weight_pseudo_labels.csv"
        ),
    },
    {
        "display_name": "Blue House",
        "source_bucket": "blue_house",
        "weight_column": "estimated_weight_g",
        "sample_column": None,
        "model_column": None,
        "path": Path(
            "reports/blue_house_weight_pseudo_labels_farmshare_nov22/"
            "alpha_density_pair091_v1/merged/track_estimates_selected_aggregation.csv"
        ),
    },
)

BLUE_HOUSE_MODEL = (
    "cat1a_color_alpha_density__sw3_percentile_95_"
    "confidence_weighted_mean_pair091"
)

COLORS = {
    "GoodFarms": "#2A9D8F",
    "Danone": "#457B9D",
    "Blue House": "#E76F51",
}


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def load_rows(project_root: Path) -> list[dict[str, object]]:
    combined: list[dict[str, object]] = []
    for spec in SOURCE_SPECS:
        source_path = project_root / spec["path"]
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing finalized source: {source_path}")
        with source_path.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        for row in rows:
            weight = float(row[str(spec["weight_column"])])
            if not math.isfinite(weight):
                raise ValueError(f"Non-finite weight in {source_path}: {row}")
            if spec["sample_column"]:
                sample_id = row[str(spec["sample_column"])]
            else:
                sample_id = f"{row['video_id']}::{row['track_label']}"
            model = (
                row[str(spec["model_column"])]
                if spec["model_column"]
                else BLUE_HOUSE_MODEL
            )
            combined.append(
                {
                    "source_bucket": spec["source_bucket"],
                    "source_display_name": spec["display_name"],
                    "sample_id": sample_id,
                    "video_id": row.get("video_id", ""),
                    "track_id": row.get("track_id", ""),
                    "track_label": row.get("track_label", ""),
                    "predicted_weight_g": weight,
                    "pseudo_label_model": model,
                    "source_csv": str(spec["path"]),
                }
            )
    return combined


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary: list[dict[str, object]] = []
    for display_name in ("GoodFarms", "Danone", "Blue House"):
        values = [
            float(row["predicted_weight_g"])
            for row in rows
            if row["source_display_name"] == display_name
        ]
        summary.append(
            {
                "source": display_name,
                "berry_count": len(values),
                "minimum_g": min(values),
                "q1_g": percentile(values, 0.25),
                "median_g": median(values),
                "mean_g": fmean(values),
                "q3_g": percentile(values, 0.75),
                "maximum_g": max(values),
                "below_0_g_count": sum(value < 0 for value in values),
                "above_65_g_count": sum(value > 65 for value in values),
            }
        )
    return summary


def draw_plot(
    rows: list[dict[str, object]],
    output_path: Path,
    *,
    logarithmic: bool,
) -> None:
    names = ("GoodFarms", "Danone", "Blue House")
    positions = (3, 2, 1)
    values_by_name = {
        name: [
            float(row["predicted_weight_g"])
            for row in rows
            if row["source_display_name"] == name
        ]
        for name in names
    }

    figure, axis = plt.subplots(figsize=(14, 7.5), constrained_layout=True)
    randomizer = random.Random(20261130)
    for name, position in zip(names, positions, strict=True):
        values = values_by_name[name]
        plot = axis.boxplot(
            [values],
            positions=[position],
            vert=False,
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            whis=1.5,
            boxprops={"linewidth": 1.6, "edgecolor": "#263238"},
            whiskerprops={"linewidth": 1.5, "color": "#263238"},
            capprops={"linewidth": 1.5, "color": "#263238"},
            medianprops={"linewidth": 2.2, "color": "#111111"},
        )
        plot["boxes"][0].set_facecolor(COLORS[name])
        plot["boxes"][0].set_alpha(0.38)
        y_values = [position + randomizer.uniform(-0.18, 0.18) for _ in values]
        axis.scatter(
            values,
            y_values,
            s=28,
            color=COLORS[name],
            alpha=0.68,
            edgecolors="white",
            linewidths=0.35,
            zorder=3,
        )

    axis.set_yticks(positions)
    axis.set_yticklabels(
        [f"{name} (n={len(values_by_name[name])})" for name in names],
        fontsize=12,
    )
    axis.set_ylim(0.45, 3.55)
    axis.set_xlabel("Pseudo-labeled weight prediction (g)", fontsize=13)
    axis.grid(axis="x", color="#cfd8dc", alpha=0.58, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if logarithmic:
        axis.set_xscale("log")
        ticks = [5, 10, 20, 30, 40, 65, 100, 200, 500, 1000, 2000]
        axis.set_xticks(ticks)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        axis.set_xlim(4, 2200)
        subtitle = "All 440 predictions shown; logarithmic x-axis preserves retained high-weight outliers"
    else:
        axis.set_xlim(0, 2000)
        subtitle = "All 440 predictions shown on a linear x-axis"
    figure.suptitle(
        "Pseudo-Labeled Strawberry Weight Distributions by Source",
        fontsize=20,
        fontweight="bold",
        y=1.02,
    )
    axis.set_title(subtitle, fontsize=11.5, color="#455a64", pad=12)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run(args: argparse.Namespace) -> None:
    project_root = args.project_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows = load_rows(project_root)
    summary_rows = summarize(rows)
    write_csv(output_root / "combined_pseudo_labeled_weights.csv", rows)
    write_csv(output_root / "corpus_summary.csv", summary_rows)
    draw_plot(
        rows,
        output_root / "weight_prediction_distributions_by_source.png",
        logarithmic=True,
    )
    draw_plot(
        rows,
        output_root / "weight_prediction_distributions_by_source_linear.png",
        logarithmic=False,
    )

    manifest = {
        "status": "complete",
        "total_pseudo_labeled_berries": len(rows),
        "source_counts": {
            row["source"]: row["berry_count"] for row in summary_rows
        },
        "selected_sources": [str(spec["path"]) for spec in SOURCE_SPECS],
        "blue_house_selected_model": BLUE_HOUSE_MODEL,
        "primary_figure": "weight_prediction_distributions_by_source.png",
        "note": (
            "The logarithmic x-axis is used only for visualization; all stored weights "
            "remain unmodified gram predictions."
        ),
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("reports/combined_weight_pseudo_labeled_corpus_nov30"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
