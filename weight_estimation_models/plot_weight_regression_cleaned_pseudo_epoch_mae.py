#!/usr/bin/env python3
"""Plot train and validation MAE for the cleaned-pseudo 12-run screen."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "runs/weight_regression_cleaned_pseudo_12x10_dec3"
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_dec3_cleaned_pseudo/ten_epoch_screen_analysis"
)

REGIME_LABELS = {
    0: "R1: 50 GT + 0 pseudo",
    1: "R2: 50 GT + 50 pseudo (GT coefficient 1)",
    2: "R3: 50 GT + 100 pseudo (GT coefficient 2)",
    3: "R4: 50 GT + 200 pseudo (GT coefficient 4)",
    4: "R5: 50 GT + 309 pseudo (GT coefficient 6)",
    5: "R6: 0 GT + 359 pseudo",
}
REGIME_COLORS = {
    0: "#0072B2",
    1: "#009E73",
    2: "#E69F00",
    3: "#D55E00",
    4: "#CC79A7",
    5: "#4D4D4D",
}
ARCHITECTURE_STYLES = {
    "convnext_tiny": {"label": "ConvNeXt-Tiny", "linestyle": "-", "marker": "o"},
    "dinov2_vits14": {"label": "DINOv2 ViT-S/14", "linestyle": "--", "marker": "s"},
}


def collect_histories(results_root: Path) -> pd.DataFrame:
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
    if len(rows) != 12:
        raise ValueError(f"Expected 12 history files, found {len(rows)}")
    frame = pd.concat(rows, ignore_index=True)
    epoch_counts = frame.groupby(["architecture", "regime_index"])["epoch"].nunique()
    if epoch_counts.nunique() != 1:
        raise ValueError(f"History files have inconsistent epoch counts: {epoch_counts.to_dict()}")
    return frame.sort_values(["architecture", "regime_index", "epoch"])


def plot_metric(
    data: pd.DataFrame,
    metric: str,
    title: str,
    subtitle: str,
    output_path: Path,
    y_max: float,
    transition_epoch: float | None,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 20,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 9.5,
        }
    )
    fig, ax = plt.subplots(figsize=(15.5, 8.5))
    fig.subplots_adjust(left=0.07, right=0.70, top=0.86, bottom=0.12)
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
            markersize=6.5,
            markeredgecolor="white",
            markeredgewidth=0.7,
            alpha=0.95,
        )

    ax.set_title(title, loc="left", fontweight="bold", pad=24)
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
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean absolute error (g)")
    min_epoch = int(data["epoch"].min())
    max_epoch = int(data["epoch"].max())
    tick_step = 1 if max_epoch - min_epoch < 12 else 2
    ax.set_xticks(range(min_epoch, max_epoch + 1, tick_step))
    ax.set_xlim(min_epoch - 0.3, max_epoch + 0.3)
    ax.set_ylim(0, y_max)
    if transition_epoch is not None:
        ax.axvline(
            transition_epoch,
            color="#6B7280",
            linestyle=":",
            linewidth=1.5,
            alpha=0.9,
        )
        ax.text(
            transition_epoch + 0.15,
            y_max * 0.965,
            "Dropout changed",
            color="#52606A",
            fontsize=9.5,
            ha="left",
            va="top",
        )
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#59636A")

    regime_handles = [
        Line2D([0], [0], color=REGIME_COLORS[index], linewidth=3, label=REGIME_LABELS[index])
        for index in range(6)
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
        bbox_to_anchor=(0.72, 0.84),
        frameon=False,
    )
    fig.add_artist(first_legend)
    fig.legend(
        handles=architecture_handles,
        title="Architecture (line)",
        loc="upper left",
        bbox_to_anchor=(0.72, 0.39),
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
    parser.add_argument("--screen-label", default="Cleaned-Pseudo Ten-Epoch Screen")
    parser.add_argument(
        "--subtitle",
        default="Pseudo labels above 65 g removed; one prediction per unique berry; lower MAE is better",
    )
    parser.add_argument("--transition-epoch", type=float)
    args = parser.parse_args()

    data = collect_histories(args.results_root.resolve())
    args.output_root.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_root / "all_epoch_metrics.csv", index=False)
    y_max = max(float(data["train_mae_g"].max()), float(data["validation_mae_g"].max()))
    y_max = max(5.0, (int(y_max / 5.0) + 2) * 5.0)
    plot_metric(
        data,
        "train_mae_g",
        f"Training-Set MAE Across the {args.screen_label}",
        args.subtitle,
        args.output_root / "training_mae_by_epoch.png",
        y_max,
        args.transition_epoch,
    )
    plot_metric(
        data,
        "validation_mae_g",
        f"Internal-Validation MAE Across the {args.screen_label}",
        args.subtitle,
        args.output_root / "validation_mae_by_epoch.png",
        y_max,
        args.transition_epoch,
    )
    plot_metric(
        data,
        "validation_weighted_mae_g",
        f"Weighted Internal-Validation MAE Across the {args.screen_label}",
        args.subtitle,
        args.output_root / "weighted_validation_mae_by_epoch.png",
        y_max,
        args.transition_epoch,
    )
    print(args.output_root / "training_mae_by_epoch.png")
    print(args.output_root / "validation_mae_by_epoch.png")
    print(args.output_root / "weighted_validation_mae_by_epoch.png")


if __name__ == "__main__":
    main()
