#!/usr/bin/env python3
"""Compare the two GT-weighted epoch-26-to-35 continuation trials."""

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
    PROJECT_ROOT / "farmshare_results/weight_regression_gt_weighted_two_trials_35ep_dec3"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_experiment_nov30/gt_weighted_two_trials_35epoch_dec3"
)

TRIALS = {
    "lr5e5": {
        "folder": "weight_regression_gt_weighted_r3_r6_lr5e5_epochs26_35_dec3",
        "title": "Trial A: LR 5e-5, dropout 0.3",
        "transition": "LR 5e-5",
    },
    "lr1e4_dropout04": {
        "folder": "weight_regression_gt_weighted_r3_r6_lr1e4_dropout04_epochs26_35_dec3",
        "title": "Trial B: LR 1e-4, dropout 0.4",
        "transition": "dropout 0.4",
    },
}
ARCHITECTURES = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "dinov2_vits14": "DINOv2 ViT-S/14",
}
REGIMES = {
    2: ("R3: 50 GT + 100 pseudo", "#E69F00"),
    3: ("R4: 50 GT + 200 pseudo", "#D55E00"),
    4: ("R5: 50 GT + 300 pseudo", "#CC79A7"),
    5: ("R6: 50 GT + 379 pseudo", "#8064A2"),
}


def collect(results_root: Path, split: str) -> pd.DataFrame:
    metric = f"{split}_gt_mae_g"
    rows: list[pd.DataFrame] = []
    for trial, config in TRIALS.items():
        model_root = results_root / config["folder"] / "models"
        paths = sorted(model_root.glob("*/regime_*/history.csv"))
        if len(paths) != 8:
            raise ValueError(f"Expected 8 histories for {trial}, found {len(paths)}")
        for path in paths:
            architecture = path.parents[1].name
            regime_index = int(path.parent.name.split("_")[1])
            history = pd.read_csv(path)
            epochs = history["epoch"].astype(int).tolist()
            if epochs != list(range(1, 36)):
                raise ValueError(f"Expected epochs 1-35 in {path}; found {epochs}")
            selected = history[
                ["epoch", "learning_rate", "dropout", "weight_decay", metric]
            ].rename(columns={metric: "gt_mae_g"})
            selected.insert(0, "regime_index", regime_index)
            selected.insert(0, "architecture", architecture)
            selected.insert(0, "trial", trial)
            rows.append(selected)
    frame = pd.concat(rows, ignore_index=True)
    expected = len(TRIALS) * len(ARCHITECTURES) * len(REGIMES) * 35
    if len(frame) != expected:
        raise ValueError(f"Expected {expected} points, found {len(frame)}")
    return frame


def verify_shared_prefix(data: pd.DataFrame) -> None:
    columns = ["epoch", "learning_rate", "dropout", "weight_decay", "gt_mae_g"]
    for architecture in ARCHITECTURES:
        for regime_index in REGIMES:
            subset = data[
                (data["architecture"] == architecture)
                & (data["regime_index"] == regime_index)
                & (data["epoch"] <= 25)
            ]
            first = subset[subset["trial"] == "lr5e5"][columns].reset_index(drop=True)
            second = subset[subset["trial"] == "lr1e4_dropout04"][columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(first, second, check_exact=True)


def render(data: pd.DataFrame, output_path: Path, split: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9.5,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.79, top=0.84, bottom=0.09, hspace=0.24, wspace=0.12)
    y_max = max(10.0, float(data["gt_mae_g"].max()))
    y_max = (int(y_max / 2.0) + 2) * 2.0

    for row_index, (trial, trial_config) in enumerate(TRIALS.items()):
        for column_index, (architecture, architecture_label) in enumerate(ARCHITECTURES.items()):
            ax = axes[row_index, column_index]
            subset = data[(data["trial"] == trial) & (data["architecture"] == architecture)]
            for regime_index, (_, color) in REGIMES.items():
                series = subset[subset["regime_index"] == regime_index].sort_values("epoch")
                ax.plot(
                    series["epoch"],
                    series["gt_mae_g"],
                    color=color,
                    marker="o",
                    linewidth=2.0,
                    markersize=4.2,
                    alpha=0.97,
                )
            ax.axvline(20.5, color="#87939A", linewidth=1.1, linestyle=":")
            ax.axvline(25.5, color="#444B50", linewidth=1.25, linestyle="--")
            ax.text(20.7, y_max * 0.955, "LR 1e-4", color="#6D787E", fontsize=8.5)
            ax.text(
                25.7,
                y_max * 0.875,
                trial_config["transition"],
                color="#33393D",
                fontsize=8.5,
            )
            if row_index == 0:
                ax.set_title(architecture_label, fontweight="bold", pad=10)
            if column_index == 0:
                ax.set_ylabel(f"{trial_config['title']}\nGT-only MAE (g)")
            if row_index == 1:
                ax.set_xlabel("Epoch")
            ax.set_xlim(0.5, 35.5)
            ax.set_ylim(0, y_max)
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35])
            ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.78)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#59636A")

    if split == "validation":
        title = "GT-Weighted Continuations: Clean-Label Validation Through Epoch 35"
        subtitle = (
            "Same 10 GT validation berries per regime; both trials fork the identical epoch-25 "
            "checkpoint; lower MAE is better"
        )
    else:
        title = "GT-Weighted Continuations: Clean-Label Training Through Epoch 35"
        subtitle = (
            "Same 40 GT training berries per regime; both trials fork the identical epoch-25 "
            "checkpoint; lower MAE is better"
        )
    fig.suptitle(title, x=0.07, y=0.955, ha="left", fontsize=22, fontweight="bold")
    fig.text(0.07, 0.905, subtitle, ha="left", color="#52606A", fontsize=11.5)

    regime_handles = [
        Line2D([0], [0], color=color, linewidth=3, marker="o", label=label)
        for label, color in REGIMES.values()
    ]
    transition_handles = [
        Line2D([0], [0], color="#87939A", linestyle=":", linewidth=1.5, label="Epoch 21: LR 1e-4"),
        Line2D([0], [0], color="#444B50", linestyle="--", linewidth=1.5, label="Epoch 26: trial intervention"),
    ]
    first = fig.legend(
        handles=regime_handles,
        title="Data regime (color)",
        loc="upper left",
        bbox_to_anchor=(0.81, 0.75),
        frameon=False,
    )
    fig.add_artist(first)
    fig.legend(
        handles=transition_handles,
        title="Schedule markers",
        loc="upper left",
        bbox_to_anchor=(0.81, 0.45),
        frameon=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    for split in ("validation", "train"):
        data = collect(args.results_root, split)
        verify_shared_prefix(data)
        stem = "gt_only_validation" if split == "validation" else "gt_only_training"
        data.to_csv(args.output_root / f"{stem}_mae_two_trials_35epoch.csv", index=False)
        output_path = args.output_root / f"{stem}_mae_two_trials_35epoch.png"
        render(data, output_path, split)
        print(output_path)


if __name__ == "__main__":
    main()

