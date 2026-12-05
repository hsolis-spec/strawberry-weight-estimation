#!/usr/bin/env python3
"""Compare GT-only validation MAE for original and GT-weighted R3-R6 runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORIGINAL_ROOT = PROJECT_ROOT / "farmshare_results/weight_regression_14x10_completed_20261202"
DEFAULT_WEIGHTED_ROOT = PROJECT_ROOT / "farmshare_results/weight_regression_gt_weighted_r3_r6_10ep_dec2"
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/prepared_datasets"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/weight_regression_experiment_nov30/gt_weighted_comparison_dec3"

ARCHITECTURES = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "dinov2_vits14": "DINOv2 ViT-S/14",
}
REGIMES = {
    2: ("R3: 50 GT + 100 pseudo", "#E69F00"),
    3: ("R4: 50 GT + 200 pseudo", "#D55E00"),
    4: ("R5: 50 GT + 300 pseudo", "#CC79A7"),
    5: ("R6: 50 GT + 379 pseudo", "#7B61A8"),
}


def collect_original_gt_metrics(
    original_root: Path, dataset_root: Path, split: str
) -> pd.DataFrame:
    if split not in {"train", "validation"}:
        raise ValueError(f"Unsupported split: {split}")
    expected_gt_count = 40 if split == "train" else 10
    rows: list[dict[str, object]] = []
    for architecture in ARCHITECTURES:
        for regime_index in REGIMES:
            regime_folder = next(
                (dataset_root / "regimes").glob(f"regime_{regime_index:02d}_*")
            )
            sources = (
                pd.read_csv(regime_folder / "samples.csv")
                .set_index("sample_id")["label_source"]
                .to_dict()
            )
            model_folder = original_root / "models" / architecture / regime_folder.name
            for epoch in range(1, 11):
                predictions = pd.read_csv(model_folder / f"{split}_predictions_epoch_{epoch:03d}.csv")
                predictions["label_source"] = predictions["sample_id"].map(sources)
                gt = predictions[predictions["label_source"] == "ground_truth"]
                if len(gt) != expected_gt_count:
                    raise ValueError(
                        f"Expected {expected_gt_count} GT {split} berries for {architecture}/"
                        f"{regime_folder.name}/epoch {epoch}; found {len(gt)}"
                    )
                rows.append(
                    {
                        "architecture": architecture,
                        "regime_index": regime_index,
                        "epoch": epoch,
                        "branch": "Original unweighted loss",
                        "gt_mae_g": float(gt["absolute_error_g"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def collect_weighted_gt_metrics(weighted_root: Path, split: str) -> pd.DataFrame:
    if split not in {"train", "validation"}:
        raise ValueError(f"Unsupported split: {split}")
    rows: list[pd.DataFrame] = []
    for path in sorted((weighted_root / "models").glob("*/regime_*/history.csv")):
        architecture = path.parents[1].name
        regime_index = int(path.parent.name.split("_")[1])
        if architecture not in ARCHITECTURES or regime_index not in REGIMES:
            continue
        history = pd.read_csv(path)
        if history["epoch"].astype(int).tolist() != list(range(1, 11)):
            raise ValueError(f"Expected epochs 1-10 in {path}")
        metric = f"{split}_gt_mae_g"
        selected = history[["epoch", metric]].copy()
        selected = selected.rename(columns={metric: "gt_mae_g"})
        selected.insert(0, "regime_index", regime_index)
        selected.insert(0, "architecture", architecture)
        selected["branch"] = "GT-weighted loss"
        rows.append(selected)
    if len(rows) != 8:
        raise ValueError(f"Expected 8 weighted histories, found {len(rows)}")
    return pd.concat(rows, ignore_index=True)


def plot(
    data: pd.DataFrame,
    output_root: Path,
    *,
    title: str,
    subtitle: str,
    y_label: str,
    filename: str,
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
        subset = data[data["architecture"] == architecture]
        for regime_index, (_, color) in REGIMES.items():
            regime = subset[subset["regime_index"] == regime_index]
            for branch, style in (
                (
                    "Original unweighted loss",
                    {"linestyle": "--", "markerfacecolor": "white", "alpha": 0.72},
                ),
                (
                    "GT-weighted loss",
                    {"linestyle": "-", "markerfacecolor": color, "alpha": 0.98},
                ),
            ):
                series = regime[regime["branch"] == branch].sort_values("epoch")
                ax.plot(
                    series["epoch"],
                    series["gt_mae_g"],
                    color=color,
                    linestyle=style["linestyle"],
                    marker="o",
                    markerfacecolor=style["markerfacecolor"],
                    markeredgecolor=color,
                    markeredgewidth=1.2,
                    linewidth=2.2,
                    markersize=5.8,
                    alpha=style["alpha"],
                )
        ax.set_title(architecture_label, fontweight="bold", pad=12)
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, 11))
        ax.set_xlim(0.7, 10.3)
        ax.set_ylim(0, y_max)
        ax.grid(True, color="#D7DDE1", linewidth=0.8, alpha=0.78)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#59636A")
    axes[0].set_ylabel(y_label)

    fig.suptitle(
        title,
        x=0.07,
        y=0.94,
        ha="left",
        fontsize=23,
        fontweight="bold",
    )
    fig.text(
        0.07,
        0.875,
        subtitle,
        ha="left",
        color="#52606A",
        fontsize=11.5,
    )

    regime_handles = [
        Line2D([0], [0], color=color, linewidth=3, label=label)
        for label, color in REGIMES.values()
    ]
    branch_handles = [
        Line2D(
            [0], [0], color="#333333", linestyle="--", marker="o",
            markerfacecolor="white", linewidth=2.2, label="Original unweighted loss"
        ),
        Line2D(
            [0], [0], color="#333333", linestyle="-", marker="o",
            markerfacecolor="#333333", linewidth=2.2, label="GT-weighted loss"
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

    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / filename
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
    settings = {
        "validation": {
            "title": "Ground-Truth Upweighting: Clean-Label Validation Performance",
            "subtitle": "Same 10 held-out GT berries per regime; original and weighted branches trained fresh for 10 epochs; lower is better",
            "y_label": "GT-only internal-validation MAE (g)",
            "filename": "gt_only_validation_mae_original_vs_weighted.png",
        },
        "train": {
            "title": "Ground-Truth Upweighting: Clean-Label Training Performance",
            "subtitle": "Same 40 GT training berries per regime, evaluated with original unaugmented views; lower is better",
            "y_label": "GT-only training MAE (g)",
            "filename": "gt_only_training_mae_original_vs_weighted.png",
        },
    }
    for split, plot_settings in settings.items():
        original = collect_original_gt_metrics(
            args.original_root.resolve(), args.dataset_root.resolve(), split
        )
        weighted = collect_weighted_gt_metrics(args.weighted_root.resolve(), split)
        combined = pd.concat([original, weighted], ignore_index=True).sort_values(
            ["architecture", "regime_index", "branch", "epoch"]
        )
        if len(combined) != 160:
            raise ValueError(f"Expected 160 {split} plotted points, found {len(combined)}")
        csv_name = plot_settings["filename"].replace(".png", ".csv")
        combined.to_csv(args.output_root / csv_name, index=False)
        plot(combined, args.output_root, **plot_settings)
        print(args.output_root / plot_settings["filename"])


if __name__ == "__main__":
    main()
