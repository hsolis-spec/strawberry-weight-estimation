#!/usr/bin/env python3
"""Plot GT-only MAE for a weighted continuation and its 10-epoch baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.plot_gt_weighted_vs_original import (
    ARCHITECTURES,
    REGIMES,
    collect_original_gt_metrics,
)


DEFAULT_ORIGINAL_ROOT = PROJECT_ROOT / "farmshare_results/weight_regression_14x10_completed_20261202"
DEFAULT_WEIGHTED_ROOT = PROJECT_ROOT / "farmshare_results/weight_regression_gt_weighted_r3_r6_20ep_dec3"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/gt_weighted_20epoch_comparison_dec3"


def collect_weighted_metrics(weighted_root: Path, split: str) -> pd.DataFrame:
    metric = f"{split}_gt_mae_g"
    rows: list[pd.DataFrame] = []
    for path in sorted((weighted_root / "models").glob("*/regime_*/history.csv")):
        architecture = path.parents[1].name
        regime_index = int(path.parent.name.split("_")[1])
        if architecture not in ARCHITECTURES or regime_index not in REGIMES:
            continue
        history = pd.read_csv(path)
        epochs = history["epoch"].astype(int).tolist()
        if epochs != list(range(1, max(epochs) + 1)):
            raise ValueError(f"Expected contiguous epochs starting at 1 in {path}; found {epochs}")
        selected = history[["epoch", "learning_rate", "dropout", metric]].rename(
            columns={metric: "gt_mae_g"}
        )
        selected.insert(0, "regime_index", regime_index)
        selected.insert(0, "architecture", architecture)
        selected["branch"] = "GT-weighted loss"
        rows.append(selected)
    if len(rows) != 8:
        raise ValueError(f"Expected 8 weighted histories, found {len(rows)}")
    return pd.concat(rows, ignore_index=True)


def render(
    data: pd.DataFrame,
    output_path: Path,
    *,
    split: str,
    weighted_max_epoch: int,
    schedule_change_epoch: int | None,
    schedule_change_label: str | None,
    schedule_description: str,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.78, top=0.80, bottom=0.13, wspace=0.12)
    y_max = max(10.0, float(data["gt_mae_g"].max()))
    y_max = (int(y_max / 2.0) + 2) * 2.0

    for ax, (architecture, architecture_label) in zip(axes, ARCHITECTURES.items()):
        architecture_rows = data[data["architecture"] == architecture]
        for regime_index, (_, color) in REGIMES.items():
            regime_rows = architecture_rows[architecture_rows["regime_index"] == regime_index]
            for branch, linestyle, marker_face, alpha in (
                ("Original unweighted loss", "--", "white", 0.72),
                ("GT-weighted loss", "-", color, 0.98),
            ):
                series = regime_rows[regime_rows["branch"] == branch].sort_values("epoch")
                ax.plot(
                    series["epoch"],
                    series["gt_mae_g"],
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    markerfacecolor=marker_face,
                    markeredgecolor=color,
                    markeredgewidth=1.1,
                    linewidth=2.15,
                    markersize=5.1,
                    alpha=alpha,
                )
        if schedule_change_epoch is not None:
            boundary = schedule_change_epoch - 0.5
            ax.axvline(boundary, color="#7A848A", linewidth=1.2, linestyle=":", alpha=0.8)
            ax.text(
                boundary + 0.2,
                y_max * 0.965,
                schedule_change_label,
                color="#69747A",
                fontsize=9,
            )
        ax.set_title(architecture_label, fontweight="bold", pad=12)
        ax.set_xlabel("Epoch")
        ticks = [1] + list(range(2, weighted_max_epoch + 1, 2))
        if weighted_max_epoch not in ticks:
            ticks.append(weighted_max_epoch)
        ax.set_xticks(ticks)
        ax.set_xlim(0.6, weighted_max_epoch + 0.4)
        ax.set_ylim(0, y_max)
        ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.78)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#59636A")

    if split == "validation":
        title = f"Ground-Truth Upweighting: Clean-Label Validation Through Epoch {weighted_max_epoch}"
        subtitle = (
            f"Same 10 GT validation berries per regime; {schedule_description}; lower is better"
        )
        ylabel = "GT-only internal-validation MAE (g)"
    else:
        title = f"Ground-Truth Upweighting: Clean-Label Training Through Epoch {weighted_max_epoch}"
        subtitle = (
            f"Same 40 GT training berries per regime; {schedule_description}; lower is better"
        )
        ylabel = "GT-only training MAE (g)"
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.07, y=0.94, ha="left", fontsize=23, fontweight="bold")
    fig.text(0.07, 0.875, subtitle, ha="left", color="#52606A", fontsize=11.5)

    regime_handles = [
        Line2D([0], [0], color=color, linewidth=3, label=label)
        for label, color in REGIMES.values()
    ]
    branch_handles = [
        Line2D(
            [0], [0], color="#333333", linestyle="--", marker="o",
            markerfacecolor="white", linewidth=2.2, label="Original loss (epochs 1-10)"
        ),
        Line2D(
            [0], [0], color="#333333", linestyle="-", marker="o",
            markerfacecolor="#333333", linewidth=2.2,
            label=f"GT-weighted loss (epochs 1-{weighted_max_epoch})"
        ),
    ]
    first_legend = fig.legend(
        handles=regime_handles,
        title="Data regime (color)",
        loc="upper left",
        bbox_to_anchor=(0.80, 0.76),
        frameon=False,
    )
    fig.add_artist(first_legend)
    fig.legend(
        handles=branch_handles,
        title="Training objective (line)",
        loc="upper left",
        bbox_to_anchor=(0.80, 0.45),
        frameon=False,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL_ROOT)
    parser.add_argument("--weighted-root", type=Path, default=DEFAULT_WEIGHTED_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    for split in ("validation", "train"):
        original = collect_original_gt_metrics(args.original_root, args.dataset_root, split)
        weighted = collect_weighted_metrics(args.weighted_root, split)
        max_epochs = weighted.groupby(["architecture", "regime_index"])["epoch"].max().unique()
        if len(max_epochs) != 1:
            raise ValueError(f"Weighted runs have inconsistent final epochs: {max_epochs}")
        weighted_max_epoch = int(max_epochs[0])
        for column in ("dropout", "learning_rate"):
            by_epoch = weighted.groupby("epoch")[column].nunique()
            if not (by_epoch == 1).all():
                raise ValueError(f"Weighted runs do not share the same {column} schedule")
        dropout_schedule = weighted.groupby("epoch")["dropout"].first().sort_index()
        learning_rate_schedule = weighted.groupby("epoch")["learning_rate"].first().sort_index()
        dropout_changed = dropout_schedule[dropout_schedule != float(dropout_schedule.iloc[0])]
        learning_rate_changed = learning_rate_schedule[
            learning_rate_schedule != float(learning_rate_schedule.iloc[0])
        ]
        if not dropout_changed.empty and not learning_rate_changed.empty:
            raise ValueError("Plotter supports one hyperparameter transition per branch")
        if not dropout_changed.empty:
            schedule_change_epoch = int(dropout_changed.index[0])
            new_value = float(dropout_changed.iloc[0])
            schedule_change_label = f"dropout {new_value:g}"
            schedule_description = (
                f"dropout rises from {float(dropout_schedule.iloc[0]):g} to {new_value:g} "
                f"at epoch {schedule_change_epoch}"
            )
        elif not learning_rate_changed.empty:
            schedule_change_epoch = int(learning_rate_changed.index[0])
            new_value = float(learning_rate_changed.iloc[0])
            schedule_change_label = f"LR {new_value:g}"
            schedule_description = (
                f"learning rate falls from {float(learning_rate_schedule.iloc[0]):g} "
                f"to {new_value:g} at epoch {schedule_change_epoch}"
            )
        else:
            schedule_change_epoch = None
            schedule_change_label = None
            schedule_description = "training hyperparameters remain unchanged"
        combined = pd.concat([original, weighted], ignore_index=True).sort_values(
            ["architecture", "regime_index", "branch", "epoch"]
        )
        expected_points = len(ARCHITECTURES) * len(REGIMES) * (10 + weighted_max_epoch)
        if len(combined) != expected_points:
            raise ValueError(
                f"Expected {expected_points} {split} points, found {len(combined)}"
            )
        stem = "gt_only_validation" if split == "validation" else "gt_only_training"
        combined.to_csv(
            args.output_root / f"{stem}_mae_{weighted_max_epoch}epoch.csv", index=False
        )
        output_path = (
            args.output_root
            / f"{stem}_mae_original_vs_weighted_{weighted_max_epoch}epoch.png"
        )
        render(
            combined,
            output_path,
            split=split,
            weighted_max_epoch=weighted_max_epoch,
            schedule_change_epoch=schedule_change_epoch,
            schedule_change_label=schedule_change_label,
            schedule_description=schedule_description,
        )
        print(output_path)


if __name__ == "__main__":
    main()
