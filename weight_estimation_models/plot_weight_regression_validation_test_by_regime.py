#!/usr/bin/env python3
"""Plot validation and locked final-test MAE for the selected regressors."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORECARD = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_nov30/final_test_evaluation_dec2/final_test_scorecard.csv"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_SCORECARD.parent

REGIME_LABELS = {
    0: "50 GT + 0 pseudo",
    1: "50 GT + 50 pseudo",
    2: "50 GT + 100 pseudo",
    3: "50 GT + 200 pseudo",
    4: "50 GT + 300 pseudo",
    5: "50 GT + 379 pseudo",
    6: "0 GT + 429 pseudo",
}
ARCHITECTURE_STYLES = {
    "convnext_tiny": {
        "label": "ConvNeXt-Tiny",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "dinov2_vits14": {
        "label": "DINOv2 ViT-S/14",
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scorecard", type=Path, default=DEFAULT_SCORECARD)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()

    scorecard = pd.read_csv(args.scorecard.resolve())
    if len(scorecard) != 14:
        raise ValueError(f"Expected 14 selected models, found {len(scorecard)}")
    required = {"architecture", "regime_index", "selection_value", "test_mae_g"}
    missing = required - set(scorecard.columns)
    if missing:
        raise ValueError(f"Scorecard is missing columns: {sorted(missing)}")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 20,
            "axes.labelsize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(13.5, 7.5))
    for architecture, group in scorecard.groupby("architecture", sort=True):
        style = ARCHITECTURE_STYLES[architecture]
        group = group.sort_values("regime_index")
        x = group["regime_index"] + 1
        ax.plot(
            x,
            group["test_mae_g"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.5,
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
        ax.scatter(
            x,
            group["selection_value"],
            s=115,
            marker=style["marker"],
            facecolors="white",
            edgecolors=style["color"],
            linewidths=2.2,
            zorder=4,
        )

    ax.set_title(
        "Internal-Validation and Final-Test MAE by Data Regime",
        loc="left",
        fontweight="bold",
        pad=18,
    )
    ax.text(
        0,
        1.01,
        "Validation MAE selected each checkpoint; final test used one locked evaluation across 13 ground-truth berries",
        transform=ax.transAxes,
        color="#52606A",
        fontsize=11,
        ha="left",
        va="bottom",
    )
    ax.set_xlabel("Data regime")
    ax.set_ylabel("Mean absolute error (g)")
    ax.set_xticks(
        range(1, 8),
        [f"R{i + 1}\n{REGIME_LABELS[i]}" for i in range(7)],
    )
    ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)

    architecture_handles = [
        Line2D(
            [0],
            [0],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=2.5,
            markersize=8,
            label=style["label"],
        )
        for style in ARCHITECTURE_STYLES.values()
    ]
    split_handles = [
        Line2D(
            [0],
            [0],
            color="#4B5563",
            marker="o",
            linestyle="-",
            linewidth=2.5,
            markerfacecolor="#4B5563",
            markersize=8,
            label="Final-test MAE",
        ),
        Line2D(
            [0],
            [0],
            color="#4B5563",
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgewidth=2.0,
            markersize=8,
            label="Internal-validation MAE",
        ),
    ]
    architecture_legend = ax.legend(
        handles=architecture_handles,
        title="Architecture",
        frameon=False,
        loc="upper left",
    )
    ax.add_artist(architecture_legend)
    ax.legend(
        handles=split_handles,
        title="Evaluation split",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, 0.80),
    )
    fig.tight_layout()

    args.output_root.mkdir(parents=True, exist_ok=True)
    output = args.output_root / "validation_and_final_test_mae_by_regime.png"
    fig.savefig(output, dpi=220, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
