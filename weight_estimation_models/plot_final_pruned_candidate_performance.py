"""Plot mean signed error against mean Huber loss for all final candidates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.build_pruned_weight_candidate_registry import huber_loss


DEFAULT_INPUT_ROOT = PROJECT_ROOT / "reports/final_pruned_weight_candidates_nov7"
DEFAULT_OUTPUT_ROOT = DEFAULT_INPUT_ROOT / "visualizations"
HUBER_DELTA_G = 5.0

FAMILY_LABELS = {
    "red_contour_alpha_density_original_3600": "Red contour: alpha + density",
    "red_contour_alpha_depth_multiplier_top100_huber_x5_density": (
        "Red contour: alpha + depth multiplier"
    ),
    "sam2_alpha_depth_multiplier_top100_huber_x5_density": (
        "SAM2: alpha + depth multiplier"
    ),
    "vggt_convex_hull_zero_intercept": "VGGT convex hull: zero-intercept",
    "vggt_convex_hull_affine": "VGGT convex hull: affine",
    "vggt_voxel096_zero_intercept": "VGGT voxel 96: zero-intercept",
    "vggt_voxel096_affine": "VGGT voxel 96: affine",
    "vggt_voxel128_zero_intercept": "VGGT voxel 128: zero-intercept",
    "vggt_voxel128_affine": "VGGT voxel 128: affine",
    "vggt_voxel160_zero_intercept": "VGGT voxel 160: zero-intercept",
    "vggt_voxel160_affine": "VGGT voxel 160: affine",
    "vggt_voxel160_quadratic": "VGGT voxel 160: quadratic",
    "direct_sam2_area_depthpro_huber_weight": "Direct SAM2 + Depth Pro",
}

FAMILY_COLORS = {
    "red_contour_alpha_density_original_3600": "#D55E00",
    "red_contour_alpha_depth_multiplier_top100_huber_x5_density": "#E69F00",
    "sam2_alpha_depth_multiplier_top100_huber_x5_density": "#009E73",
    "vggt_convex_hull_zero_intercept": "#0072B2",
    "vggt_convex_hull_affine": "#56B4E9",
    "vggt_voxel096_zero_intercept": "#CC79A7",
    "vggt_voxel096_affine": "#8E5EA2",
    "vggt_voxel128_zero_intercept": "#7A5195",
    "vggt_voxel128_affine": "#EF5675",
    "vggt_voxel160_zero_intercept": "#2F4B7C",
    "vggt_voxel160_affine": "#FFA600",
    "vggt_voxel160_quadratic": "#4D908E",
    "direct_sam2_area_depthpro_huber_weight": "#111111",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calculate_candidate_metrics(
    registry: list[dict[str, str]], predictions: list[dict[str, str]]
) -> list[dict[str, Any]]:
    family_by_candidate = {row["candidate_id"]: row["family"] for row in registry}
    predictions_by_candidate: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        predictions_by_candidate[row["candidate_id"]].append(row)

    metrics: list[dict[str, Any]] = []
    for candidate_id, family in family_by_candidate.items():
        rows = predictions_by_candidate[candidate_id]
        if len(rows) != 11:
            raise RuntimeError(f"Expected 11 predictions for {candidate_id}, found {len(rows)}")
        residuals = np.asarray(
            [float(row["signed_weight_error_g"]) for row in rows], dtype=np.float64
        )
        metrics.append(
            {
                "candidate_id": candidate_id,
                "family": family,
                "family_label": FAMILY_LABELS[family],
                "mean_signed_error_g": float(np.mean(residuals)),
                "mean_huber_loss": huber_loss(residuals, HUBER_DELTA_G),
                "huber_delta_g": HUBER_DELTA_G,
                "berry_count": len(rows),
            }
        )
    metrics.sort(key=lambda row: (row["family"], row["candidate_id"]))
    return metrics


def plot_candidate_map(
    metrics: list[dict[str, Any]],
    output_path: Path,
    *,
    berry_count: int = 11,
    title: str = "Candidate Performance Map: Final Pruned Set (n=1,591)",
) -> None:
    family_counts = Counter(row["family"] for row in metrics)
    fig, ax = plt.subplots(figsize=(15, 9.5), constrained_layout=True)

    for family in FAMILY_LABELS:
        rows = [row for row in metrics if row["family"] == family]
        if not rows:
            continue
        ax.scatter(
            [row["mean_signed_error_g"] for row in rows],
            [row["mean_huber_loss"] for row in rows],
            s=30,
            alpha=0.72,
            color=FAMILY_COLORS[family],
            edgecolors="white",
            linewidths=0.25,
            label=f"{FAMILY_LABELS[family]} (n={family_counts[family]:,})",
        )

    ax.axvline(0, color="#555555", linestyle="--", linewidth=1.2, zorder=0)
    ax.set_title(title, fontsize=20, pad=18, fontweight="bold")
    ax.text(
        0.0,
        1.01,
        f"Mean across {berry_count} ground-truth berries; "
        "Huber delta = 5 g; lower loss is better",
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
        fontsize=9.2,
        labelspacing=0.8,
        handletextpad=0.5,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(input_root: Path, output_root: Path) -> tuple[Path, Path]:
    registry = read_csv(input_root / "candidate_registry.csv")
    predictions = read_csv(input_root / "berry_weight_predictions.csv")
    metrics = calculate_candidate_metrics(registry, predictions)
    if len(metrics) != 1591:
        raise RuntimeError(f"Expected 1,591 candidates, found {len(metrics):,}")
    metrics_path = output_root / "candidate_performance_metrics.csv"
    figure_path = output_root / "candidate_performance_map.png"
    write_csv(metrics_path, metrics)
    plot_candidate_map(metrics, figure_path)
    return figure_path, metrics_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    figure, metrics = run(args.input_root.resolve(), args.output_root.resolve())
    print(f"figure={figure}")
    print(f"metrics={metrics}")
