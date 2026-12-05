#!/usr/bin/env python3
"""Plot the three frozen VGGT affine predictions for the Danone pilot."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


MODELS = {
    "cat3_vggt_voxel096_affine__density02": (
        "VGGT voxel-96 affine",
        "#56b4e9",
    ),
    "cat3_vggt_voxel128_affine__density04": (
        "VGGT voxel-128 affine",
        "#0072b2",
    ),
    "cat3_vggt_voxel160_affine__density04": (
        "VGGT voxel-160 affine",
        "#cc79a7",
    ),
}
OFFSETS = (-0.14, 0.0, 0.14)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def run(args: argparse.Namespace) -> None:
    predictions_path = Path(args.predictions_csv).resolve()
    output_root = Path(args.output_root).resolve()
    rows = read_csv(predictions_path)

    expected = {
        (f"B{berry_index:02d}", candidate_id)
        for berry_index in range(1, 11)
        for candidate_id in MODELS
    }
    actual = {(row["pilot_berry_id"], row["candidate_id"]) for row in rows}
    if len(rows) != 30 or actual != expected:
        raise RuntimeError("Expected a complete 10-berry by 3-candidate prediction grid")

    fig, axis = plt.subplots(figsize=(14, 7.5))
    for model_index, (candidate_id, (display_name, color)) in enumerate(MODELS.items()):
        model_rows = sorted(
            (row for row in rows if row["candidate_id"] == candidate_id),
            key=lambda row: int(row["pilot_berry_id"][1:]),
        )
        x = [
            int(row["pilot_berry_id"][1:]) + OFFSETS[model_index]
            for row in model_rows
        ]
        y = [float(row["predicted_weight_g"]) for row in model_rows]
        axis.scatter(
            x,
            y,
            s=90,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=display_name,
            zorder=3,
        )

    axis.axhline(0, color="#666666", linewidth=1, linestyle=":")
    axis.axhline(
        65,
        color="#8b0000",
        linewidth=1.4,
        linestyle="--",
        label="65 g plausibility boundary",
    )
    axis.set_xticks(range(1, 11), [f"B{index:02d}" for index in range(1, 11)])
    axis.set_xlim(0.5, 10.5)
    axis.set_xlabel("Randomly selected Danone ground-truth berry")
    axis.set_ylabel("Frozen-model predicted weight (g)")
    fig.suptitle(
        "Danone Pilot: Three Frozen VGGT Weight Labelers Across 10 Berries",
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.06,
        0.935,
        "30 predictions; frozen candidates applied without Danone refitting",
        fontsize=11,
        color="#444444",
    )
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    output_root.mkdir(parents=True, exist_ok=True)
    stem = output_root / "danone_10berry_three_vggt_30dot_weight_comparison"
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--output-root", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
