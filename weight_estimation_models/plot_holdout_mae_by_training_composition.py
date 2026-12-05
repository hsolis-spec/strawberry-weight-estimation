#!/usr/bin/env python3
"""Plot holdout MAE against pseudo-label share and training-set size."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = (
    PROJECT_ROOT
    / "reports/weight_regression_cross_round_prediction_diagnostics_dec4"
    / "cross_round_model_diagnostics.csv"
)
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_regression_cross_round_holdout_ranking_dec4"
)

ARCHITECTURES = {
    "convnext_tiny": ("ConvNeXt-Tiny", "C", -0.42),
    "dinov2_vits14": ("DINOv2 ViT-S/14", "D", 0.42),
}

ROUND_STYLES = {
    "initial_training": {
        "label": "Classic / initial training",
        "marker": "o",
        "x_offset": -1.2,
    },
    "gt_upweighted": {
        "label": "GT upweighting",
        "marker": "^",
        "x_offset": 0.0,
    },
    "gt_upweighted_cleaned": {
        "label": "GT upweighting + pseudo cleaning",
        "marker": "s",
        "x_offset": 1.2,
    },
}

# Counts are unique physical berries before image augmentation.
COMPOSITIONS = {
    "initial_training": {
        0: (50, 0),
        1: (50, 50),
        2: (50, 100),
        3: (50, 200),
        4: (50, 300),
        5: (50, 379),
        6: (0, 429),
    },
    "gt_upweighted": {
        2: (50, 100),
        3: (50, 200),
        4: (50, 300),
        5: (50, 379),
    },
    "gt_upweighted_cleaned": {
        0: (50, 0),
        1: (50, 50),
        2: (50, 100),
        3: (50, 200),
        4: (50, 309),
        5: (0, 359),
    },
}


def prepare_data() -> pd.DataFrame:
    data = pd.read_csv(INPUT_CSV)
    records = []
    for row in data.itertuples(index=False):
        regime_index = int(row.regime_index)
        try:
            gt_count, pseudo_count = COMPOSITIONS[row.round_id][regime_index]
        except KeyError as exc:
            raise ValueError(
                f"Missing composition for {row.round_id} R{regime_index + 1}"
            ) from exc
        architecture_label, architecture_code, architecture_offset = ARCHITECTURES[
            row.architecture
        ]
        round_style = ROUND_STYLES[row.round_id]
        total_count = gt_count + pseudo_count
        pseudo_percent = 100.0 * pseudo_count / total_count
        records.append(
            {
                **row._asdict(),
                "architecture_label": architecture_label,
                "architecture_code": architecture_code,
                "training_method": round_style["label"],
                "gt_count": gt_count,
                "pseudo_count": pseudo_count,
                "total_training_berries": total_count,
                "pseudo_percent": pseudo_percent,
                "plot_x": (
                    pseudo_percent
                    + round_style["x_offset"]
                    + architecture_offset
                ),
            }
        )
    ranked = pd.DataFrame(records).sort_values(
        ["holdout_mae_g", "round_id", "architecture", "regime_index"]
    )
    ranked.insert(0, "holdout_mae_rank", range(1, len(ranked) + 1))
    return ranked


def plot_ranked_models(data: pd.DataFrame, output_path: Path) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "mae_blue_red",
        ["#2166AC", "#67A9CF", "#F7F7F7", "#EF8A62", "#B2182B"],
    )
    norm = Normalize(
        vmin=float(data["holdout_mae_g"].min()),
        vmax=float(data["holdout_mae_g"].max()),
    )

    fig, ax = plt.subplots(figsize=(16, 9.5))
    for round_id, style in ROUND_STYLES.items():
        group = data[data["round_id"] == round_id]
        ax.scatter(
            group["plot_x"],
            group["total_training_berries"],
            c=group["holdout_mae_g"],
            cmap=cmap,
            norm=norm,
            marker=style["marker"],
            s=195,
            edgecolors="#252525",
            linewidths=1.1,
            zorder=3,
        )

    top_three = data.nsmallest(3, "holdout_mae_g")
    for row in top_three.itertuples(index=False):
        ax.scatter(
            [row.plot_x],
            [row.total_training_berries],
            facecolors="none",
            edgecolors="#111111",
            linewidths=2.5,
            s=360,
            marker=ROUND_STYLES[row.round_id]["marker"],
            zorder=5,
        )
        ax.annotate(
            f"#{row.holdout_mae_rank}",
            xy=(row.plot_x, row.total_training_berries),
            xytext=(
                -18 if row.holdout_mae_rank == 3 else 18,
                17 + 12 * (row.holdout_mae_rank - 1),
            ),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "color": "#404040", "linewidth": 0.9},
            fontsize=9,
            fontweight="bold",
            color="#202020",
            zorder=6,
        )

    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax,
        pad=0.02,
        fraction=0.045,
    )
    colorbar.set_label("Holdout-test MAE (g): blue = lower, red = higher", fontsize=11)

    method_handles = [
        Line2D(
            [0],
            [0],
            marker=style["marker"],
            linestyle="None",
            markerfacecolor="#8E9AA3",
            markeredgecolor="#252525",
            markersize=10,
            label=style["label"],
        )
        for style in ROUND_STYLES.values()
    ]
    method_legend = ax.legend(
        handles=method_handles,
        title="Training method (shape)",
        loc="upper left",
        frameon=False,
    )
    ax.add_artist(method_legend)
    ax.text(
        0.012,
        0.805,
        "Architecture within each method pair:\nConvNeXt-Tiny = left\nDINOv2 ViT-S/14 = right",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color="#404B53",
    )

    ax.set_xlim(-4, 104)
    ax.set_ylim(20, 455)
    ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("Pseudolabeled share of training dataset (%)", fontsize=12)
    ax.set_ylabel("Total training dataset size (GT + pseudo berries)", fontsize=12)
    ax.grid(color="#D6DDE1", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Holdout-Test Performance by Training-Data Composition",
        x=0.075,
        y=0.98,
        ha="left",
        fontsize=22,
        fontweight="bold",
    )
    fig.text(
        0.075,
        0.94,
        "All 34 dev-selected checkpoints; marker shape encodes training method and color encodes test MAE",
        ha="left",
        fontsize=11,
        color="#52606A",
    )
    fig.text(
        0.075,
        0.025,
        "Counts represent unique physical berries before augmentation. Small horizontal offsets separate otherwise coincident models; exact values are preserved in the companion CSV.",
        ha="left",
        fontsize=9.5,
        color="#52606A",
    )
    fig.tight_layout(rect=(0.04, 0.055, 0.98, 0.91))
    fig.savefig(output_path, dpi=240, facecolor="white")
    fig.savefig(output_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    ranked = prepare_data()
    ranked.to_csv(OUTPUT_ROOT / "holdout_model_ranking.csv", index=False)
    plot_ranked_models(
        ranked,
        OUTPUT_ROOT / "holdout_mae_by_training_composition.png",
    )
    top_three = ranked.nsmallest(3, "holdout_mae_g")
    lines = ["# Top Three Holdout Models", ""]
    for row in top_three.itertuples(index=False):
        lines.append(
            f"{row.holdout_mae_rank}. {row.round_label}; "
            f"{row.architecture_label}; R{int(row.regime_index) + 1}; "
            f"epoch {int(row.selected_epoch)}; MAE {row.holdout_mae_g:.3f} g"
        )
    (OUTPUT_ROOT / "TOP_THREE_HOLDOUT_MODELS.md").write_text("\n".join(lines) + "\n")
    print(OUTPUT_ROOT / "holdout_mae_by_training_composition.png")
    print(OUTPUT_ROOT / "holdout_model_ranking.csv")
    print(top_three[["holdout_mae_rank", "round_label", "architecture_label", "regime_label", "selected_epoch", "holdout_mae_g"]].to_string(index=False))


if __name__ == "__main__":
    main()
