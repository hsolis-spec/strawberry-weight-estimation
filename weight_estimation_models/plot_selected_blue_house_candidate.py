"""Highlight the frozen Blue House labeler on the held-out dev map."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.plot_final_pruned_candidate_performance import (
    FAMILY_COLORS,
)


DEFAULT_INPUT = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "final_pruned_32frame_deterministic_8view_vggt_ls001_ls010"
    / "visualizations/candidate_performance_metrics.csv"
)
DEFAULT_OUTPUT = DEFAULT_INPUT.with_name(
    "candidate_performance_map_selected_blue_house_labeler.png"
)
DEFAULT_CANDIDATE_ID = (
    "cat1a_color_alpha_density__sw3_percentile_95_confidence_weighted_mean_pair091"
)


def read_metrics(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_selected_candidate(
    metrics: list[dict[str, str]], candidate_id: str, output_path: Path
) -> None:
    selected = [row for row in metrics if row["candidate_id"] == candidate_id]
    if len(selected) != 1:
        raise RuntimeError(
            f"Expected one selected candidate row, found {len(selected)}"
        )
    selected_row = selected[0]
    others = [row for row in metrics if row["candidate_id"] != candidate_id]

    selected_x = float(selected_row["mean_signed_error_g"])
    selected_y = float(selected_row["mean_huber_loss"])
    selected_color = FAMILY_COLORS[selected_row["family"]]

    fig, ax = plt.subplots(figsize=(15, 9.5), constrained_layout=True)
    ax.scatter(
        [float(row["mean_signed_error_g"]) for row in others],
        [float(row["mean_huber_loss"]) for row in others],
        s=30,
        alpha=0.48,
        color="#B8B8B8",
        edgecolors="white",
        linewidths=0.25,
        label=f"Other candidates (n={len(others):,})",
    )
    ax.scatter(
        [selected_x],
        [selected_y],
        s=105,
        alpha=1.0,
        color=selected_color,
        edgecolors="#202020",
        linewidths=1.1,
        zorder=5,
        label="Selected Blue House labeler (n=1)",
    )
    ax.annotate(
        "Selected Blue House labeler\n"
        "Alpha + density rerun\n"
        f"Mean signed error: {selected_x:+.03f} g\n"
        f"Mean Huber loss: {selected_y:.03f}",
        xy=(selected_x, selected_y),
        xytext=(64, 70),
        textcoords="offset points",
        fontsize=10,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "white",
            "edgecolor": selected_color,
            "linewidth": 1.2,
            "alpha": 0.97,
        },
        arrowprops={
            "arrowstyle": "->",
            "color": selected_color,
            "linewidth": 1.4,
        },
        zorder=6,
    )

    ax.axvline(0, color="#555555", linestyle="--", linewidth=1.2, zorder=0)
    ax.set_title(
        "Candidate Performance Map: Held-Out Dev Set (n=1,591)",
        fontsize=20,
        pad=18,
        fontweight="bold",
    )
    ax.text(
        0.0,
        1.01,
        "Mean across 10 ground-truth berries; Huber delta = 5 g; "
        "lower loss is better",
        transform=ax.transAxes,
        fontsize=11,
        color="#444444",
    )
    ax.set_xlabel("Mean signed error (g)", fontsize=13)
    ax.set_ylabel("Mean Huber loss", fontsize=13)
    ax.grid(True, color="#D9D9D9", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=10,
        labelspacing=0.9,
        handletextpad=0.6,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--candidate-id", default=DEFAULT_CANDIDATE_ID)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    plot_selected_candidate(
        read_metrics(args.input.resolve()),
        args.candidate_id,
        args.output.resolve(),
    )
    print(args.output.resolve())
