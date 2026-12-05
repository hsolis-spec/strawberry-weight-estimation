"""Render volume-loss diagnostics for the alpha/depth-scale experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = PROJECT_ROOT / "reports/deterministic_slice_depth_scale_calibration_oct27"
FIGURE_SIZE = (14.5, 9.0)
FIGURE_DPI = 160


def style_axis(axis: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_title(title, fontsize=19, pad=12)
    axis.set_xlabel(xlabel, fontsize=13)
    axis.set_ylabel(ylabel, fontsize=13)
    axis.grid(True, alpha=0.25)
    axis.tick_params(labelsize=11)


def save_scatter(
    data: pd.DataFrame,
    x_column: str,
    title: str,
    xlabel: str,
    y_column: str,
    ylabel: str,
    output: Path,
) -> None:
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.scatter(
        data[x_column],
        data[y_column],
        s=19,
        alpha=0.48,
        color="#2878B5",
        edgecolors="none",
    )
    style_axis(axis, title, xlabel, ylabel)
    figure.tight_layout()
    figure.savefig(output, dpi=FIGURE_DPI)
    plt.close(figure)


def save_categorical_scatter(
    data: pd.DataFrame,
    category_column: str,
    categories: list[str],
    colors: list[str],
    title: str,
    legend_title: str,
    y_column: str,
    ylabel: str,
    output: Path,
) -> None:
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for category, color in zip(categories, colors):
        selected = data[data[category_column] == category]
        axis.scatter(
            selected["hidden_thickness_ratio_alpha"],
            selected[y_column],
            s=19,
            alpha=0.48,
            color=color,
            edgecolors="none",
            label=f"{category} (n={len(selected):,})",
        )
    style_axis(axis, title, "Hidden-thickness ratio alpha", ylabel)
    axis.legend(title=legend_title, fontsize=10, title_fontsize=11, loc="upper left")
    figure.tight_layout()
    figure.savefig(output, dpi=FIGURE_DPI)
    plt.close(figure)


def save_alpha_depth_loss_scatter(
    data: pd.DataFrame,
    y_column: str,
    metric_name: str,
    colorbar_label: str,
    output: Path,
    color_scale: str,
) -> None:
    """Plot paired scale parameters while exposing repeated structural trials."""

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    random = np.random.default_rng(20261030)
    alpha_range = float(data["hidden_thickness_ratio_alpha"].max() - data["hidden_thickness_ratio_alpha"].min())
    depth_range = float(data["depth_multiplier"].max() - data["depth_multiplier"].min())
    alpha_jitter = random.normal(0.0, max(alpha_range, 1.0) * 0.0025, len(data))
    depth_jitter = random.normal(0.0, max(depth_range, 1.0) * 0.0025, len(data))

    values = data[y_column].astype(float)
    color_map = LinearSegmentedColormap.from_list(
        "best_red_worst_black",
        [
            (0.00, "#ff2020"),
            (0.08, "#d41414"),
            (0.18, "#700909"),
            (0.30, "#180202"),
            (0.42, "#000000"),
            (1.00, "#000000"),
        ],
    )
    if color_scale == "log":
        if float(values.min()) <= 0:
            raise ValueError("Logarithmic color scaling requires positive loss values")
        normalization = LogNorm(vmin=float(values.min()), vmax=float(values.max()))
    else:
        normalization = Normalize(vmin=float(values.min()), vmax=float(values.max()))
    plotted = axis.scatter(
        data["hidden_thickness_ratio_alpha"] + alpha_jitter,
        data["depth_multiplier"] + depth_jitter,
        c=values,
        cmap=color_map,
        norm=normalization,
        s=25,
        alpha=0.78,
        edgecolors="none",
    )
    candidate_count = len(data)
    repeated_trials = int(
        data.groupby(
            ["hidden_thickness_ratio_alpha", "depth_multiplier"],
            dropna=False,
        )
        .size()
        .mode()
        .iloc[0]
    )
    style_axis(
        axis,
        f"Alpha, Depth Multiplier, and {metric_name}: All {candidate_count:,} Candidates",
        "Hidden-thickness ratio alpha",
        "Depth multiplier applied to Depth Pro distance",
    )
    axis.text(
        0.01,
        0.015,
        f"Small visual jitter separates {repeated_trials} trials sharing each sampled parameter pair.",
        transform=axis.transAxes,
        fontsize=9,
        color="#555555",
    )
    colorbar = figure.colorbar(plotted, ax=axis, pad=0.02)
    colorbar.set_label(colorbar_label, fontsize=12)
    colorbar.ax.tick_params(labelsize=10)
    figure.tight_layout()
    figure.savefig(output, dpi=FIGURE_DPI)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--metric", choices=("mse", "l1"), default="l1")
    parser.add_argument(
        "--color-scale",
        choices=("linear", "log"),
        default="linear",
        help="Color normalization for the alpha-versus-depth-multiplier figure",
    )
    args = parser.parse_args()

    results = args.results.resolve()
    candidates_path = results / "candidate_volume_metrics_ranked.csv"
    data = pd.read_csv(candidates_path)
    if data.empty:
        raise RuntimeError(f"No candidates found in {candidates_path}")
    candidate_count = len(data)

    if args.metric == "l1":
        y_column = "volume_ml_mae"
        metric_name = "Volume L1 Loss"
        ylabel = "Mean absolute volume error across 10 measured berries (mL)"
        file_tag = "volume_l1"
    else:
        y_column = "volume_ml_mse"
        metric_name = "Volume MSE"
        ylabel = "Volume MSE across 10 measured berries (mL²)"
        file_tag = "volume_mse"

    save_scatter(
        data,
        "hidden_thickness_ratio_alpha",
        f"Alpha and {metric_name}: All {candidate_count:,} Candidates",
        "Hidden-thickness ratio alpha",
        y_column,
        ylabel,
        results / f"{file_tag}_vs_alpha_all_{candidate_count}.png",
    )
    save_scatter(
        data,
        "depth_multiplier",
        f"Depth Multiplier and {metric_name}: All {candidate_count:,} Candidates",
        "Depth multiplier applied to Depth Pro distance",
        y_column,
        ylabel,
        results / f"{file_tag}_vs_depth_multiplier_all_{candidate_count}.png",
    )
    save_categorical_scatter(
        data,
        "depth_statistic",
        ["mean", "median", "percentile_05", "percentile_95"],
        ["#4C78A8", "#F28E2B", "#59A14F", "#CC79A7"],
        f"Depth Statistic, Alpha, and {metric_name}: All {candidate_count:,} Candidates",
        "Depth statistic",
        y_column,
        ylabel,
        results / f"{file_tag}_by_depth_statistic_all_{candidate_count}.png",
    )
    save_categorical_scatter(
        data,
        "track_aggregation",
        ["mean", "median", "confidence_weighted_mean"],
        ["#4C78A8", "#F28E2B", "#59A14F"],
        f"Track Aggregation, Alpha, and {metric_name}: All {candidate_count:,} Candidates",
        "Track aggregation",
        y_column,
        ylabel,
        results / f"{file_tag}_by_track_aggregation_all_{candidate_count}.png",
    )
    save_alpha_depth_loss_scatter(
        data,
        y_column,
        metric_name,
        ylabel,
        results
        / (
            f"{file_tag}_alpha_vs_depth_multiplier_all_{candidate_count}"
            f"_{args.color_scale}_color.png"
        ),
        args.color_scale,
    )

    slice_summary = (
        data.groupby("slice_width_px")[y_column]
        .agg(candidate_count="count", average_loss="mean")
        .reset_index()
    )
    slice_summary.to_csv(
        results / f"slice_width_average_{file_tag}.csv", index=False
    )
    print(f"Rendered five figures in {results}")


if __name__ == "__main__":
    main()
