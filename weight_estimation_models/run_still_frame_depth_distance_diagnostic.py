"""Measure masked Depth Pro distance on representative measured-berry stills."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.run_depth_pro_on_tracked_strawberry_masks import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    load_depth_pro_model,
    resolve_device,
    run_depth_pro_for_frame,
)
from weight_estimation_models.run_deterministic_slice_calibration_experiment import (  # noqa: E402
    VIDEO_INPUTS,
    load_selected_track_rows,
    track_to_berry_lookup,
)
from weight_estimation_models.run_deterministic_slice_weight_pipeline import (  # noqa: E402
    mask_for_track_box,
)


DEFAULT_RESULTS = (
    PROJECT_ROOT / "reports/deterministic_slice_calibration_oct21_full_recompute"
)
DEFAULT_FRAMES_PER_BERRY = 5


def select_observations(
    frames_per_berry: int,
    berry_limit: int | None,
) -> list[dict[str, str]]:
    selected = load_selected_track_rows(track_to_berry_lookup())
    by_berry: dict[str, dict[tuple[str, int], dict[str, str]]] = {}
    for video_id, by_frame in selected.items():
        for frame_index, rows in by_frame.items():
            for row in rows:
                berry_id = row["physical_berry_id"]
                key = (video_id, frame_index)
                current = by_berry.setdefault(berry_id, {}).get(key)
                if current is None or float(row["confidence"]) > float(current["confidence"]):
                    by_berry[berry_id][key] = row

    output: list[dict[str, str]] = []
    selected_berries = sorted(by_berry.items())
    if berry_limit is not None:
        selected_berries = selected_berries[:berry_limit]
    selection_quantiles = np.linspace(0.1, 0.9, frames_per_berry)
    for berry_id, unique_rows in selected_berries:
        ordered = sorted(
            unique_rows.values(),
            key=lambda row: (row["video_id"], int(row["frame_index"])),
        )
        indices = [int(round(q * (len(ordered) - 1))) for q in selection_quantiles]
        if len(set(indices)) != frames_per_berry:
            raise RuntimeError(f"Not enough distinct frames for {berry_id}")
        for selection_rank, index in enumerate(indices, start=1):
            row = dict(ordered[index])
            row["selection_rank"] = str(selection_rank)
            row["selection_quantile"] = str(selection_quantiles[selection_rank - 1])
            output.append(row)
    return output


def read_selected_frames(rows: list[dict[str, str]]) -> dict[tuple[str, int], np.ndarray]:
    requested: dict[str, set[int]] = {}
    for row in rows:
        requested.setdefault(row["video_id"], set()).add(int(row["frame_index"]))

    frames: dict[tuple[str, int], np.ndarray] = {}
    for video_id, indices in requested.items():
        capture = cv2.VideoCapture(str(VIDEO_INPUTS[video_id]["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {VIDEO_INPUTS[video_id]['video']}")
        try:
            for frame_index in sorted(indices):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read {video_id} frame {frame_index}")
                frames[(video_id, frame_index)] = frame
        finally:
            capture.release()
    return frames


def resize_panel(image: np.ndarray, width: int = 220, height: int = 220) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    if image.size == 0:
        return canvas
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
        interpolation=cv2.INTER_NEAREST if scale > 2 else cv2.INTER_AREA,
    )
    left = (width - resized.shape[1]) // 2
    top = (height - resized.shape[0]) // 2
    canvas[top : top + resized.shape[0], left : left + resized.shape[1]] = resized
    return canvas


def depth_color(depth_crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = (mask > 0) & np.isfinite(depth_crop) & (depth_crop > 0)
    output = np.full((*depth_crop.shape, 3), 235, dtype=np.uint8)
    values = depth_crop[valid]
    if values.size == 0:
        return output
    low, high = np.percentile(values, [2, 98])
    if high <= low:
        normalized = np.zeros(depth_crop.shape, dtype=np.uint8)
    else:
        normalized = np.clip((depth_crop - low) / (high - low), 0, 1)
        normalized = np.uint8(np.round(255 * normalized))
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_VIRIDIS)
    output[valid] = colored[valid]
    return output


def save_contact_sheet(
    berry_id: str,
    records: list[dict[str, object]],
    images: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    output: Path,
) -> None:
    panel_width, panel_height, label_height = 220, 220, 48
    sheet = np.full(
        (3 * (panel_height + label_height) + 52, len(records) * panel_width, 3),
        250,
        dtype=np.uint8,
    )
    cv2.putText(
        sheet,
        berry_id,
        (12, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (25, 25, 25),
        2,
        cv2.LINE_AA,
    )
    row_names = ("RGB crop", "Red-contour mask", "Masked depth")
    for column, (record, image_set) in enumerate(zip(records, images)):
        left = column * panel_width
        for image_row, (row_name, image) in enumerate(zip(row_names, image_set)):
            top = 52 + image_row * (panel_height + label_height)
            sheet[top : top + panel_height, left : left + panel_width] = resize_panel(image)
            label = row_name
            if image_row == 0:
                label = f"frame {record['frame_index']}"
            elif image_row == 2:
                label = f"mean {record['masked_mean_depth_m']:.3f} m"
            cv2.putText(
                sheet,
                label,
                (left + 8, top + panel_height + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (35, 35, 35),
                1,
                cv2.LINE_AA,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError(f"Could not write {output}")


def run_depth_measurements(
    rows: list[dict[str, str]],
    frames: dict[tuple[str, int], np.ndarray],
    checkpoint: Path,
    device_name: str,
    output_root: Path,
) -> pd.DataFrame:
    device = resolve_device(device_name)
    print(f"Loading Depth Pro on {device}", flush=True)
    model, transform = load_depth_pro_model(checkpoint, device)
    depth_cache: dict[tuple[str, int], tuple[np.ndarray, float | None]] = {}
    records: list[dict[str, object]] = []
    review_images: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for index, row in enumerate(rows, start=1):
        frame_index = int(row["frame_index"])
        key = (row["video_id"], frame_index)
        frame = frames[key]
        if key not in depth_cache:
            print(f"Depth Pro {len(depth_cache) + 1:02d}/{len(frames):02d}: {key}", flush=True)
            depth_cache[key] = run_depth_pro_for_frame(frame, model, transform)
        depth_m, focal_px = depth_cache[key]
        mask, (left, top, right, bottom) = mask_for_track_box(frame, row)
        depth_crop = depth_m[top:bottom, left:right]
        crop = frame[top:bottom, left:right].copy()
        if depth_crop.shape != mask.shape:
            raise RuntimeError(f"Mask/depth mismatch for {key}")
        valid = (mask > 0) & np.isfinite(depth_crop) & (depth_crop > 0)
        values = depth_crop[valid]
        if values.size == 0:
            raise RuntimeError(f"No valid masked depth for {key}, track {row['track_id']}")

        overlay = crop.copy()
        green = np.zeros_like(crop)
        green[:] = (70, 220, 100)
        overlay[mask > 0] = cv2.addWeighted(crop, 0.45, green, 0.55, 0)[mask > 0]
        record = {
            "physical_berry_id": row["physical_berry_id"],
            "video_id": row["video_id"],
            "track_id": int(row["track_id"]),
            "frame_index": frame_index,
            "selection_rank": int(row["selection_rank"]),
            "selection_quantile": float(row["selection_quantile"]),
            "detector_confidence": float(row["confidence"]),
            "mask_area_px": int(np.count_nonzero(mask)),
            "box_area_px": int(mask.size),
            "mask_fraction_of_box": float(np.count_nonzero(mask) / mask.size),
            "valid_masked_depth_pixels": int(values.size),
            "masked_mean_depth_m": float(np.mean(values)),
            "masked_median_depth_m": float(np.median(values)),
            "masked_p05_depth_m": float(np.percentile(values, 5)),
            "masked_p95_depth_m": float(np.percentile(values, 95)),
            "estimated_focal_length_px": focal_px,
        }
        records.append(record)
        review_images.setdefault(row["physical_berry_id"], []).append(
            (crop, overlay, depth_color(depth_crop, mask))
        )

    frame_table = pd.DataFrame(records).sort_values(
        ["physical_berry_id", "selection_rank"]
    )
    for berry_id, berry_records in frame_table.groupby("physical_berry_id", sort=True):
        ordered_records = berry_records.sort_values("selection_rank").to_dict("records")
        save_contact_sheet(
            berry_id,
            ordered_records,
            review_images[berry_id],
            output_root / "masked_still_review" / f"{berry_id}.png",
        )
    return frame_table


def summarize_berries(frame_table: pd.DataFrame) -> pd.DataFrame:
    return (
        frame_table.groupby("physical_berry_id", sort=True)
        .agg(
            sampled_frame_count=("frame_index", "size"),
            mean_masked_depth_m=("masked_mean_depth_m", "mean"),
            between_frame_depth_std_m=("masked_mean_depth_m", "std"),
            minimum_frame_mean_depth_m=("masked_mean_depth_m", "min"),
            maximum_frame_mean_depth_m=("masked_mean_depth_m", "max"),
            mean_mask_area_px=("mask_area_px", "mean"),
            mean_mask_fraction_of_box=("mask_fraction_of_box", "mean"),
            mean_estimated_focal_length_px=("estimated_focal_length_px", "mean"),
        )
        .reset_index()
    )


def build_direct_distance_points(
    prior_points: pd.DataFrame, summary: pd.DataFrame
) -> pd.DataFrame:
    included_berries = set(summary["physical_berry_id"])
    filtered = prior_points[prior_points["physical_berry_id"].isin(included_berries)]
    points = filtered.drop(columns=["mean_volume_equivalent_depth_m"]).merge(
        summary[["physical_berry_id", "mean_masked_depth_m"]],
        on="physical_berry_id",
        how="left",
        validate="many_to_one",
    )
    if points["mean_masked_depth_m"].isna().any():
        raise RuntimeError("Missing direct masked depth for plotted trial points")
    return points


def plot_direct_distance(points: pd.DataFrame, output: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(13.5, 8.5))
    color_map = {
        "mean": "#0072B2",
        "median": "#009E73",
        "percentile_05": "#D55E00",
        "percentile_95": "#CC79A7",
    }
    for _, rows in points.groupby("candidate_id", sort=False):
        rows = rows.sort_values("mean_masked_depth_m")
        color = color_map[str(rows["depth_statistic"].iloc[0])]
        axis.plot(
            rows["mean_masked_depth_m"],
            rows["weight_l1_error_g"],
            color=color,
            alpha=0.13,
            linewidth=0.85,
            marker="o",
            markersize=2.4,
        )
    for label, color in color_map.items():
        axis.plot([], [], color=color, marker="o", linewidth=1.4, label=label)
    axis.set_title(
        "Weight L1 Error vs. Direct Masked Depth Pro Distance\n"
        "100 Random Calibration Trials; Directly Sampled Measured Berries"
    )
    axis.set_xlabel("Mean Depth Pro distance within red-contour mask (meters)")
    axis.set_ylabel("Absolute weight error, L1 (grams)")
    axis.legend(title="Trial depth statistic", frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--frames-per-berry", type=int, default=DEFAULT_FRAMES_PER_BERRY)
    parser.add_argument("--berry-limit", type=int)
    args = parser.parse_args()

    rows = select_observations(args.frames_per_berry, args.berry_limit)
    berry_count = len({row["physical_berry_id"] for row in rows})
    expected_rows = berry_count * args.frames_per_berry
    if len(rows) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} selected observations, found {len(rows)}"
        )
    run_tag = f"{berry_count}berries_{args.frames_per_berry}frames"
    frames = read_selected_frames(rows)
    frame_table = run_depth_measurements(
        rows, frames, args.checkpoint, args.device, args.results
    )
    summary = summarize_berries(frame_table)
    prior_points = pd.read_csv(
        args.results / "depth_distance_l1_random_100_trials.csv"
    )
    points = build_direct_distance_points(prior_points, summary)

    frame_table.to_csv(
        args.results / f"masked_depth_selected_stills_{run_tag}.csv", index=False
    )
    summary.to_csv(args.results / f"masked_depth_per_berry_{run_tag}.csv", index=False)
    points.to_csv(
        args.results / f"direct_depth_distance_l1_random_100_trials_{run_tag}.csv",
        index=False,
    )
    graph = (
        args.results
        / f"direct_depth_distance_vs_weight_l1_random_100_trials_{run_tag}.png"
    )
    plot_direct_distance(points, graph)

    correlations = points.groupby("candidate_id").apply(
        lambda frame: frame["mean_masked_depth_m"].corr(frame["weight_l1_error_g"]),
        include_groups=False,
    )
    diagnostics = {
        "frames_per_berry": args.frames_per_berry,
        "selected_frame_count": int(len(frame_table)),
        "physical_berry_count": int(summary["physical_berry_id"].nunique()),
        "trial_count": int(points["candidate_id"].nunique()),
        "plot_point_count": int(len(points)),
        "distance_definition": "mean across five stills of arithmetic mean Depth Pro metric depth inside red-contour mask",
        "distance_range_m": [
            float(summary["mean_masked_depth_m"].min()),
            float(summary["mean_masked_depth_m"].max()),
        ],
        "mean_per_trial_pearson_distance_vs_l1": float(correlations.mean()),
        "minimum_per_trial_pearson": float(correlations.min()),
        "maximum_per_trial_pearson": float(correlations.max()),
    }
    (args.results / f"direct_depth_distance_diagnostic_summary_{run_tag}.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
