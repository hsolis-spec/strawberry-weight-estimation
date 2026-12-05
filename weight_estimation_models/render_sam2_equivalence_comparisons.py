#!/usr/bin/env python3
"""Render old video-propagated versus new per-view SAM2 masks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_manifests(root: Path) -> dict[str, dict]:
    return {
        path.parent.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / "berries").glob("*/manifest.json"))
    }


def mask_overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    result = image.astype(np.float32).copy()
    color_array = np.asarray(color, dtype=np.float32)
    result[mask] = result[mask] * 0.42 + color_array * 0.58
    return np.clip(result, 0, 255).astype(np.uint8)


def crop_bounds(old_mask: np.ndarray, new_mask: np.ndarray, box: list[float]) -> tuple[int, int, int, int]:
    union = old_mask | new_mask
    ys, xs = np.where(union)
    x1 = min(float(box[0]), float(xs.min()))
    y1 = min(float(box[1]), float(ys.min()))
    x2 = max(float(box[2]), float(xs.max() + 1))
    y2 = max(float(box[3]), float(ys.max() + 1))
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    pad = max(width, height) * 0.85
    frame_height, frame_width = union.shape
    return (
        max(0, int(np.floor(x1 - pad))),
        max(0, int(np.floor(y1 - pad))),
        min(frame_width, int(np.ceil(x2 + pad))),
        min(frame_height, int(np.ceil(y2 + pad))),
    )


def draw_box(axis: plt.Axes, box: list[float], crop: tuple[int, int, int, int]) -> None:
    left, top, _, _ = crop
    x1, y1, x2, y2 = (float(value) for value in box)
    axis.add_patch(
        Rectangle(
            (x1 - left, y1 - top),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor="#00e5ff",
            linewidth=2.0,
        )
    )


def run(args: argparse.Namespace) -> Path:
    old_root = Path(args.old_root).resolve()
    new_root = Path(args.new_root).resolve()
    comparison_rows = read_csv(Path(args.mask_comparison_csv).resolve())
    old_manifests = load_manifests(old_root)
    new_manifests = load_manifests(new_root)

    selections: list[tuple[str, int, str]] = []
    for berry_id in sorted(old_manifests):
        rows = [row for row in comparison_rows if row["physical_berry_id"] == berry_id]
        rows.sort(key=lambda row: float(row["mask_iou"]))
        worst = rows[0]
        median_iou = float(np.median([float(row["mask_iou"]) for row in rows]))
        representative = min(rows[1:], key=lambda row: abs(float(row["mask_iou"]) - median_iou))
        selections.extend(
            [
                (berry_id, int(worst["frame_index"]), "largest disagreement"),
                (berry_id, int(representative["frame_index"]), "representative disagreement"),
            ]
        )

    fig, axes = plt.subplots(len(selections), 4, figsize=(16, 22), constrained_layout=True)
    for row_index, (berry_id, frame_index, description) in enumerate(selections):
        old_views = {int(row["frame_index"]): row for row in old_manifests[berry_id]["views"]}
        new_views = {int(row["frame_index"]): row for row in new_manifests[berry_id]["views"]}
        old_view = old_views[frame_index]
        new_view = new_views[frame_index]
        image_bgr = cv2.imread(str(old_root / old_view["full_image"]), cv2.IMREAD_COLOR)
        old_mask = cv2.imread(str(old_root / old_view["full_mask"]), cv2.IMREAD_GRAYSCALE) > 127
        new_mask = cv2.imread(str(new_root / new_view["full_mask"]), cv2.IMREAD_GRAYSCALE) > 127
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        crop = crop_bounds(old_mask, new_mask, old_view["box_xyxy"])
        left, top, right, bottom = crop
        image_crop = image[top:bottom, left:right]
        old_crop = old_mask[top:bottom, left:right]
        new_crop = new_mask[top:bottom, left:right]
        overlap = old_crop & new_crop
        old_only = old_crop & ~new_crop
        new_only = new_crop & ~old_crop
        difference = np.full((*old_crop.shape, 3), 238, dtype=np.uint8)
        difference[overlap] = (50, 170, 75)
        difference[old_only] = (45, 105, 210)
        difference[new_only] = (225, 55, 55)
        union = old_mask | new_mask
        intersection = old_mask & new_mask
        iou = float(intersection.sum() / union.sum())

        panels = (
            image_crop,
            mask_overlay(image_crop, old_crop, (55, 120, 235)),
            mask_overlay(image_crop, new_crop, (235, 80, 55)),
            difference,
        )
        titles = (
            f"{berry_id} | frame {frame_index} | {description}\n"
            f"IoU {iou:.3f} | mask area {int(old_mask.sum())} -> {int(new_mask.sum())} px\n"
            "Same source frame",
            "Original: video propagation",
            "Recent: independent image prompt",
            "Pixel-level difference",
        )
        for column, (panel, title) in enumerate(zip(panels, titles)):
            axis = axes[row_index, column]
            axis.imshow(panel)
            if column < 3:
                draw_box(axis, old_view["box_xyxy"], crop)
            axis.set_title(title, fontsize=11)
            axis.axis("off")

    fig.suptitle(
        "SAM2 Equivalence Audit: Temporal Propagation vs Independent Per-View Prompting",
        fontsize=18,
        fontweight="bold",
    )
    fig.legend(
        handles=[
            Patch(color="#32aa4b", label="Overlap"),
            Patch(color="#2d69d2", label="Original mask only"),
            Patch(color="#e13737", label="Recent mask only"),
            Patch(facecolor="none", edgecolor="#00e5ff", label="Detector box"),
        ],
        loc="lower center",
        ncol=4,
        frameon=True,
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", required=True)
    parser.add_argument("--new-root", required=True)
    parser.add_argument("--mask-comparison-csv", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(run(parse_args()))
