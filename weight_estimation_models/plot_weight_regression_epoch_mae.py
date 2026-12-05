#!/usr/bin/env python3
"""Plot train and internal-validation MAE across a weight-regression screen."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = (
    PROJECT_ROOT
    / "farmshare_results/weight_regression_14x3_completed_20261202"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_nov30/three_epoch_screen_analysis"
)

REGIME_LABELS = {
    0: "50 GT + 0 pseudo",
    1: "50 GT + 50 pseudo",
    2: "50 GT + 100 pseudo",
    3: "50 GT + 200 pseudo",
    4: "50 GT + 300 pseudo",
    5: "50 GT + 379 pseudo",
    6: "0 GT + 429 pseudo",
}
REGIME_COLORS = {
    0: "#0072B2",
    1: "#009E73",
    2: "#E69F00",
    3: "#D55E00",
    4: "#CC79A7",
    5: "#7B61A8",
    6: "#4D4D4D",
}
ARCHITECTURE_STYLES = {
    "convnext_tiny": {"label": "ConvNeXt-Tiny", "linestyle": "-", "marker": "o"},
    "dinov2_vits14": {"label": "DINOv2 ViT-S/14", "linestyle": "--", "marker": "s"},
}
EPOCH_NAMES = {3: "Three", 10: "Ten", 15: "Fifteen", 25: "Twenty-Five"}


def collect_histories(results_root: Path) -> tuple[pd.DataFrame, int]:
    rows: list[pd.DataFrame] = []
    for path in sorted((results_root / "models").glob("*/regime_*/history.csv")):
        architecture = path.parents[1].name
        regime = path.parent.name
        regime_index = int(regime.split("_")[1])
        history = pd.read_csv(path)
        history.insert(0, "architecture", architecture)
        history.insert(1, "regime_index", regime_index)
        history.insert(2, "regime", regime)
        rows.append(history)
    if len(rows) != 14:
        raise ValueError(f"Expected 14 history files, found {len(rows)}")
    frame = pd.concat(rows, ignore_index=True)
    epochs = sorted(frame["epoch"].astype(int).unique())
    if not epochs or epochs != list(range(1, max(epochs) + 1)):
        raise ValueError(f"Expected contiguous epochs beginning at 1, found {epochs}")
    expected_rows = 14 * len(epochs)
    if len(frame) != expected_rows:
        raise ValueError(f"Expected {expected_rows} history rows, found {len(frame)}")
    return frame.sort_values(["architecture", "regime_index", "epoch"]), max(epochs)


def plot_metric(
    data: pd.DataFrame,
    metric: str,
    title: str,
    output_path: Path,
    y_max: float,
    max_epoch: int,
    branch_label: str | None = None,
    phase_note: str | None = None,
    intervention_start_epoch: int | None = None,
    second_intervention_start_epoch: int | None = None,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 20,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
        }
    )
    fig, ax = plt.subplots(figsize=(15.5, 8.5))
    fig.subplots_adjust(left=0.07, right=0.72, top=0.86, bottom=0.12)
    if intervention_start_epoch is not None:
        first_boundary = intervention_start_epoch - 0.5
        first_end = (
            second_intervention_start_epoch - 0.5
            if second_intervention_start_epoch is not None
            else max_epoch + 0.3
        )
        ax.axvspan(first_boundary, first_end, color="#ECEFF1", alpha=0.75, zorder=0)
        ax.axvline(
            first_boundary, color="#6B7280", linestyle=":", linewidth=1.5, zorder=1
        )
        if second_intervention_start_epoch is not None:
            second_boundary = second_intervention_start_epoch - 0.5
            ax.axvspan(
                second_boundary, max_epoch + 0.3, color="#E3F2FD", alpha=0.75, zorder=0
            )
            ax.axvline(
                second_boundary,
                color="#3978A8",
                linestyle=":",
                linewidth=1.5,
                zorder=1,
            )
    for (architecture, regime_index), group in data.groupby(
        ["architecture", "regime_index"], sort=True
    ):
        style = ARCHITECTURE_STYLES[architecture]
        ax.plot(
            group["epoch"],
            group[metric],
            color=REGIME_COLORS[regime_index],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=2.3,
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.8,
            alpha=0.95,
        )

    display_title = f"{title} — {branch_label}" if branch_label else title
    ax.set_title(display_title, loc="left", fontweight="bold", pad=24)
    subtitle = "One prediction per unique berry using original views; lower MAE is better"
    ax.text(
        0,
        1.01,
        subtitle,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color="#52606A",
        fontsize=11,
    )
    if phase_note:
        phase_display = phase_note.replace("  |  ", "\n").replace(" | ", "\n")
        ax.text(
            0.985,
            0.965,
            phase_display,
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="#374151",
            fontsize=9.5,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "white",
                "edgecolor": "#9CA3AF",
                "alpha": 0.94,
            },
            zorder=10,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean absolute error (g)")
    ax.set_xticks(list(range(1, max_epoch + 1)))
    ax.set_xlim(0.7, max_epoch + 0.3)
    ax.set_ylim(0, y_max)
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#59636A")

    regime_handles = [
        Line2D(
            [0],
            [0],
            color=REGIME_COLORS[index],
            linewidth=3,
            label=f"Regime {index + 1}: {REGIME_LABELS[index]}",
        )
        for index in range(7)
    ]
    architecture_handles = [
        Line2D(
            [0],
            [0],
            color="#222222",
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=2.3,
            markersize=7,
            label=style["label"],
        )
        for style in ARCHITECTURE_STYLES.values()
    ]
    first_legend = fig.legend(
        handles=regime_handles,
        title="Data regime (color)",
        loc="upper left",
        bbox_to_anchor=(0.75, 0.84),
        frameon=False,
    )
    fig.add_artist(first_legend)
    fig.legend(
        handles=architecture_handles,
        title="Architecture (line)",
        loc="upper left",
        bbox_to_anchor=(0.75, 0.40),
        frameon=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--branch-label")
    parser.add_argument("--phase-note")
    parser.add_argument("--intervention-start-epoch", type=int)
    parser.add_argument("--second-intervention-start-epoch", type=int)
    args = parser.parse_args()

    data, max_epoch = collect_histories(args.results_root.resolve())
    args.output_root.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_root / "all_epoch_metrics.csv", index=False)
    y_max = max(float(data["train_mae_g"].max()), float(data["validation_mae_g"].max()))
    y_max = max(5.0, (int(y_max / 5.0) + 2) * 5.0)
    epoch_label = EPOCH_NAMES.get(max_epoch, str(max_epoch))
    plot_metric(
        data,
        "train_mae_g",
        f"Training-Set MAE Across the {epoch_label}-Epoch Screen",
        args.output_root / "training_mae_by_epoch.png",
        y_max,
        max_epoch,
        args.branch_label,
        args.phase_note,
        args.intervention_start_epoch,
        args.second_intervention_start_epoch,
    )
    plot_metric(
        data,
        "validation_mae_g",
        f"Internal-Validation MAE Across the {epoch_label}-Epoch Screen",
        args.output_root / "validation_mae_by_epoch.png",
        y_max,
        max_epoch,
        args.branch_label,
        args.phase_note,
        args.intervention_start_epoch,
        args.second_intervention_start_epoch,
    )
    print(args.output_root / "training_mae_by_epoch.png")
    print(args.output_root / "validation_mae_by_epoch.png")


if __name__ == "__main__":
    main()
