"""Run Depth Pro on final tracked strawberry masks and extract size features.

This layer uses the selected YOLOv8n epoch-12 + BoT-SORT tracks, applies the
chosen red-color + contour-refined mask inside each tracked box, and samples
Apple Depth Pro metric depth for those masked pixels.

The output is intentionally a feature/proxy table, not a validated gram model.
Without physically weighed strawberries, the geometry-based weight values are
rough uncalibrated placeholders.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEPTH_PRO_VENDOR_SRC = PROJECT_ROOT / "weight_estimation_models/depth_pro_vendor/ml-depth-pro/src"
if str(DEPTH_PRO_VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(DEPTH_PRO_VENDOR_SRC))

from detection_models.architecture_trials.run_track_mask_visual_experiment import (  # noqa: E402
    clamp_box,
    contour_refined_mask,
    red_color_mask,
    select_top_boxes_for_track,
)


DEFAULT_VIDEO = (
    PROJECT_ROOT
    / "datasets/danone_ripe_only_clean_hand_labeled_corpus_july30"
    / "video_label_pairs/project37_video_01_validation/video.mp4"
)
DEFAULT_TRACKS = (
    PROJECT_ROOT
    / "reports/rendered_tracker_predictions/yolov8n_epoch12_botsort_top_configs"
    / "yolov8n_epoch12_botsort_best_f1_high0p01_low0p001_new0p01_buf15_match0p98_min5_tracks.csv"
)
DEFAULT_SELECTED_BOXES = (
    PROJECT_ROOT
    / "reports/strawberry_mask_visual_experiment/yolov8n_epoch12_botsort_best_f1_top3"
    / "selected_track_boxes.csv"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/depth_pro_weight_layer/yolov8n_epoch12_botsort_best_f1_red_contour_top3"
)
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "weight_estimation_models/depth_pro_vendor/ml-depth-pro/checkpoints/depth_pro.pt"
)

MASK_COLOR = (60, 220, 120)
DEPTH_COLOR = (255, 255, 255)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def coerce_track_row(row: dict[str, Any]) -> dict[str, Any]:
    output = dict(row)
    output["frame_index"] = int(output["frame_index"])
    output["track_id"] = int(output["track_id"])
    output["confidence"] = float(output["confidence"])
    for key in ("x1", "y1", "x2", "y2"):
        output[key] = float(output[key])
    if "selection_rank" in output and output["selection_rank"] not in ("", None):
        output["selection_rank"] = int(output["selection_rank"])
    return output


def load_or_select_boxes(
    tracks_csv: Path,
    selected_boxes_csv: Path | None,
    boxes_per_track: int,
    random_seed: int,
    tie_decimals: int,
) -> list[dict[str, Any]]:
    if selected_boxes_csv is not None and selected_boxes_csv.exists():
        return [coerce_track_row(row) for row in read_csv_dicts(selected_boxes_csv)]

    rows = [coerce_track_row(row) for row in read_csv_dicts(tracks_csv)]
    by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_track[int(row["track_id"])].append(row)

    rng = random.Random(random_seed)
    selected_rows: list[dict[str, Any]] = []
    for track_id in sorted(by_track):
        selected, tie_info = select_top_boxes_for_track(
            by_track[track_id],
            boxes_per_track,
            rng,
            tie_decimals,
        )
        for rank, row in enumerate(selected, start=1):
            selected_row = dict(row)
            selected_row["selection_rank"] = rank
            selected_row["track_frame_count"] = len(by_track[track_id])
            selected_row["tie_cutoff_confidence_key"] = tie_info["cutoff_confidence_key"]
            selected_row["tie_candidates_at_cutoff"] = tie_info["tied_at_cutoff"]
            selected_row["randomly_selected_from_tie"] = tie_info["randomly_selected_from_tie"]
            selected_rows.append(selected_row)
    return selected_rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_video_frames(video_path: Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    frames: dict[int, np.ndarray] = {}
    for frame_index in sorted(frame_indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
        frames[frame_index] = frame
    capture.release()
    return frames


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def load_depth_pro_model(checkpoint: Path, device: torch.device):
    if not checkpoint.exists():
        raise FileNotFoundError(f"Depth Pro checkpoint not found: {checkpoint}")
    try:
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    except ImportError as error:
        raise RuntimeError(
            "Depth Pro could not be imported. Ensure the vendored src path exists and "
            "`timm` plus `pillow_heif` are installed in the active environment."
        ) from error

    config = DEFAULT_MONODEPTH_CONFIG_DICT
    config.checkpoint_uri = str(checkpoint)
    model, transform = depth_pro.create_model_and_transforms(config=config, device=device)
    model.eval()
    return model, transform


def depth_preview(depth_m: np.ndarray) -> np.ndarray:
    finite = depth_m[np.isfinite(depth_m) & (depth_m > 0)]
    if finite.size == 0:
        return np.zeros(depth_m.shape, dtype=np.uint8)
    near = float(np.percentile(finite, 2))
    far = float(np.percentile(finite, 98))
    if far <= near:
        return np.zeros(depth_m.shape, dtype=np.uint8)
    clipped = np.clip(depth_m, near, far)
    normalized = (clipped - near) / (far - near)
    return ((1.0 - normalized) * 255).astype(np.uint8)


def run_depth_pro_for_frame(
    frame_bgr: np.ndarray,
    model,
    transform,
) -> tuple[np.ndarray, float | None]:
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image_tensor = transform(frame_rgb)
    with torch.no_grad():
        prediction = model.infer(image_tensor, f_px=None)
    depth_m = prediction["depth"].detach().cpu().numpy().astype(np.float32)
    focal = prediction.get("focallength_px")
    if focal is None:
        focal_px = None
    else:
        focal_px = float(focal.detach().cpu().numpy().reshape(-1)[0])
    return depth_m, focal_px


def mask_for_box(frame_bgr: np.ndarray, row: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = frame_bgr.shape[:2]
    box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
    left, top, right, bottom = clamp_box(box, width, height, margin_fraction=0.0)
    crop = frame_bgr[top:bottom, left:right]
    if crop.size == 0:
        return np.zeros((1, 1), dtype=np.uint8), (left, top, right, bottom)
    red = red_color_mask(crop)
    contour, _ = contour_refined_mask(crop, red)
    return contour, (left, top, right, bottom)


def finite_positive(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values) & (values > 0)]


def percentile_or_empty(values: np.ndarray, percentile: float) -> float | str:
    clean = finite_positive(values)
    if clean.size == 0:
        return ""
    return float(np.percentile(clean, percentile))


def estimate_box_features(
    row: dict[str, Any],
    frame_bgr: np.ndarray,
    depth_m: np.ndarray,
    focal_length_px: float | None,
    density_g_per_cm3: float,
    thickness_ratio: float,
) -> tuple[dict[str, Any], np.ndarray, tuple[int, int, int, int]]:
    mask, (left, top, right, bottom) = mask_for_box(frame_bgr, row)
    depth_crop = depth_m[top:bottom, left:right]
    if depth_crop.shape != mask.shape:
        mask = cv2.resize(mask, (depth_crop.shape[1], depth_crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    selected_depth = depth_crop[mask > 0]
    clean_depth = finite_positive(selected_depth)

    box_width_px = max(0.0, float(row["x2"]) - float(row["x1"]))
    box_height_px = max(0.0, float(row["y2"]) - float(row["y1"]))
    mask_area_px = int(np.count_nonzero(mask))
    mask_ratio = float(mask_area_px / mask.size) if mask.size else 0.0
    median_depth_m = float(np.median(clean_depth)) if clean_depth.size else ""
    mean_depth_m = float(np.mean(clean_depth)) if clean_depth.size else ""
    p10_depth_m = percentile_or_empty(selected_depth, 10)
    p90_depth_m = percentile_or_empty(selected_depth, 90)

    meters_per_pixel_median = ""
    box_width_cm = ""
    box_height_cm = ""
    mask_area_cm2 = ""
    equivalent_diameter_cm = ""
    ellipsoid_volume_cm3 = ""
    mask_area_volume_proxy_cm3 = ""
    geometry_weight_g_uncalibrated = ""
    if clean_depth.size and focal_length_px is not None and focal_length_px > 0:
        depth_values = clean_depth.astype(np.float64)
        median_depth_float = float(np.median(depth_values))
        meters_per_pixel_median = median_depth_float / focal_length_px
        box_width_m = box_width_px * meters_per_pixel_median
        box_height_m = box_height_px * meters_per_pixel_median
        box_width_cm = box_width_m * 100.0
        box_height_cm = box_height_m * 100.0

        pixel_area_m2 = np.square(depth_values / focal_length_px)
        mask_area_m2 = float(np.sum(pixel_area_m2))
        mask_area_cm2 = mask_area_m2 * 10_000.0
        equivalent_diameter_cm = 2.0 * math.sqrt(mask_area_cm2 / math.pi) if mask_area_cm2 > 0 else ""

        thickness_m = min(box_width_m, box_height_m) * thickness_ratio
        ellipsoid_volume_m3 = (
            (4.0 / 3.0)
            * math.pi
            * (box_width_m / 2.0)
            * (box_height_m / 2.0)
            * (thickness_m / 2.0)
        )
        ellipsoid_volume_cm3 = ellipsoid_volume_m3 * 1_000_000.0

        # Mask area times assumed thickness is only a rough proxy; it needs
        # weighed strawberries before it can be converted into reliable grams.
        mask_area_volume_proxy_cm3 = mask_area_m2 * thickness_m * 1_000_000.0
        geometry_weight_g_uncalibrated = mask_area_volume_proxy_cm3 * density_g_per_cm3

    output = {
        **row,
        "mask_method": "red_color_contour_refined",
        "depth_model_name": "apple/ml-depth-pro",
        "depth_units": "meters",
        "focallength_px": "" if focal_length_px is None else focal_length_px,
        "box_width_px": box_width_px,
        "box_height_px": box_height_px,
        "mask_area_px": mask_area_px,
        "mask_area_ratio": mask_ratio,
        "mask_depth_valid_px": int(clean_depth.size),
        "mask_depth_valid_ratio": float(clean_depth.size / mask_area_px) if mask_area_px else 0.0,
        "depth_median_m": median_depth_m,
        "depth_mean_m": mean_depth_m,
        "depth_p10_m": p10_depth_m,
        "depth_p90_m": p90_depth_m,
        "meters_per_pixel_median": meters_per_pixel_median,
        "box_width_cm": box_width_cm,
        "box_height_cm": box_height_cm,
        "mask_area_cm2": mask_area_cm2,
        "mask_equivalent_diameter_cm": equivalent_diameter_cm,
        "ellipsoid_volume_cm3_from_box": ellipsoid_volume_cm3,
        "mask_area_volume_proxy_cm3": mask_area_volume_proxy_cm3,
        "geometry_weight_g_uncalibrated": geometry_weight_g_uncalibrated,
        "assumed_density_g_per_cm3": density_g_per_cm3,
        "assumed_thickness_ratio": thickness_ratio,
        "calibration_status": "uncalibrated_no_weighed_strawberries",
    }
    return output, mask, (left, top, right, bottom)


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(key, "")
        if value in ("", None):
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def median(values: list[float]) -> float | str:
    return float(np.median(values)) if values else ""


def mean(values: list[float]) -> float | str:
    return float(np.mean(values)) if values else ""


def confidence_weighted_mean(rows: list[dict[str, Any]], key: str) -> float | str:
    weighted = []
    weights = []
    for row in rows:
        value = row.get(key, "")
        if value in ("", None):
            continue
        try:
            weighted.append(float(value) * float(row.get("confidence", 1.0)))
            weights.append(float(row.get("confidence", 1.0)))
        except (TypeError, ValueError):
            continue
    if not weighted or not weights or sum(weights) == 0:
        return ""
    return float(sum(weighted) / sum(weights))


def aggregate_tracks(per_box_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in per_box_rows:
        by_track[int(row["track_id"])].append(row)

    summary_rows = []
    metrics = [
        "confidence",
        "depth_median_m",
        "box_width_cm",
        "box_height_cm",
        "mask_area_cm2",
        "mask_equivalent_diameter_cm",
        "ellipsoid_volume_cm3_from_box",
        "mask_area_volume_proxy_cm3",
        "geometry_weight_g_uncalibrated",
    ]
    for track_id in sorted(by_track):
        rows = sorted(by_track[track_id], key=lambda row: int(row["selection_rank"]))
        summary: dict[str, Any] = {
            "track_id": track_id,
            "num_selected_boxes": len(rows),
            "selected_frame_indices": ";".join(str(int(row["frame_index"])) for row in rows),
            "max_confidence": max(float(row["confidence"]) for row in rows),
            "mean_confidence": mean(numeric_values(rows, "confidence")),
            "calibration_status": "uncalibrated_no_weighed_strawberries",
            "depth_model_name": "apple/ml-depth-pro",
            "mask_method": "red_color_contour_refined",
        }
        for metric in metrics:
            values = numeric_values(rows, metric)
            summary[f"{metric}_median"] = median(values)
            summary[f"{metric}_mean"] = mean(values)
            summary[f"{metric}_confidence_weighted_mean"] = confidence_weighted_mean(rows, metric)
        summary_rows.append(summary)
    return summary_rows


def normalize_depth_crop(depth_crop: np.ndarray) -> np.ndarray:
    finite = depth_crop[np.isfinite(depth_crop) & (depth_crop > 0)]
    if finite.size == 0:
        return np.zeros(depth_crop.shape, dtype=np.uint8)
    near = float(np.percentile(finite, 5))
    far = float(np.percentile(finite, 95))
    if far <= near:
        return np.zeros(depth_crop.shape, dtype=np.uint8)
    normalized = (np.clip(depth_crop, near, far) - near) / (far - near)
    return ((1.0 - normalized) * 255).astype(np.uint8)


def resize_panel(image: np.ndarray, size: tuple[int, int] = (280, 220)) -> np.ndarray:
    width, height = size
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(width / max(1, w), height / max(1, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    left = (width - new_w) // 2
    top = (height - new_h) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def draw_text(image: np.ndarray, text: str, x: int, y: int, scale: float = 0.45) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (35, 35, 35), 1, cv2.LINE_AA)


def make_cell(image: np.ndarray, title: str, footer: str = "") -> np.ndarray:
    width, image_height = 300, 220
    header, footer_height = 34, 28
    cell = np.full((header + image_height + footer_height, width, 3), 255, dtype=np.uint8)
    draw_text(cell, title, 8, 22, scale=0.47)
    panel = resize_panel(image, (width - 16, image_height))
    cell[header:header + image_height, 8:width - 8] = panel
    if footer:
        draw_text(cell, footer, 8, header + image_height + 19, scale=0.38)
    cv2.rectangle(cell, (0, 0), (width - 1, cell.shape[0] - 1), (220, 220, 220), 1)
    return cell


def render_track_depth_sheets(
    output_root: Path,
    per_box_rows: list[dict[str, Any]],
    frames: dict[int, np.ndarray],
    depth_cache: dict[int, tuple[np.ndarray, float | None]],
) -> list[str]:
    by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in per_box_rows:
        by_track[int(row["track_id"])].append(row)
    sheet_paths = []
    sheet_dir = output_root / "depth_contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for track_id in sorted(by_track):
        row_images = []
        for row in sorted(by_track[track_id], key=lambda item: int(item["selection_rank"])):
            frame = frames[int(row["frame_index"])]
            depth_m, _ = depth_cache[int(row["frame_index"])]
            box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            left, top, right, bottom = clamp_box(box, frame.shape[1], frame.shape[0], margin_fraction=0.0)
            context_left, context_top, context_right, context_bottom = clamp_box(
                box,
                frame.shape[1],
                frame.shape[0],
                margin_fraction=0.85,
            )
            context = frame[context_top:context_bottom, context_left:context_right].copy()
            cv2.rectangle(
                context,
                (left - context_left, top - context_top),
                (right - context_left, bottom - context_top),
                (70, 210, 255),
                2,
            )
            crop = frame[top:bottom, left:right].copy()
            mask, _ = mask_for_box(frame, row)
            mask_contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask_cutout = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            mask_cutout = cv2.addWeighted(mask_cutout, 0.25, np.full_like(mask_cutout, 255), 0.75, 0)
            if mask.shape[:2] == crop.shape[:2] and int(np.count_nonzero(mask)) > 0:
                mask_cutout[mask > 0] = crop[mask > 0]
                cv2.drawContours(mask_cutout, mask_contours, -1, MASK_COLOR, 2)
            depth_crop = depth_m[top:bottom, left:right]
            depth_panel = cv2.applyColorMap(normalize_depth_crop(depth_crop), cv2.COLORMAP_VIRIDIS)
            if mask.shape[:2] == depth_panel.shape[:2] and int(np.count_nonzero(mask)) > 0:
                depth_panel[mask == 0] = cv2.addWeighted(
                    depth_panel,
                    0.15,
                    np.full_like(depth_panel, 245),
                    0.85,
                    0,
                )[mask == 0]
                cv2.drawContours(depth_panel, mask_contours, -1, DEPTH_COLOR, 1)

            row_label = f"track {track_id} rank {int(row['selection_rank'])} frame {int(row['frame_index'])}"
            depth_label = (
                f"depth {float(row['depth_median_m']):.2f}m"
                if row.get("depth_median_m") not in ("", None)
                else "depth n/a"
            )
            size_label = (
                f"area {float(row['mask_area_cm2']):.1f}cm2"
                if row.get("mask_area_cm2") not in ("", None)
                else "area n/a"
            )
            panels = [
                make_cell(context, "Context", row_label),
                make_cell(crop, "Track crop", f"conf {float(row['confidence']):.3f}"),
                make_cell(mask_cutout, "Red + contour mask", f"mask {float(row['mask_area_ratio']):.2f}"),
                make_cell(depth_panel, "Depth Pro masked depth", f"{depth_label} | {size_label}"),
            ]
            row_images.append(np.hstack(panels))
        sheet = np.vstack(row_images)
        path = sheet_dir / f"track_{track_id:04d}_depth_sheet.png"
        cv2.imwrite(str(path), sheet)
        sheet_paths.append(str(path))
    return sheet_paths


def write_index(output_root: Path, summary: dict[str, Any], track_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Depth Pro Strawberry Track Feature Layer",
        "",
        "This run applies Apple Depth Pro to selected boxes from the final",
        "YOLOv8n epoch 12 + BoT-SORT Best F1 tracker output. Strawberry pixels",
        "are selected with the red-color + contour-refined mask.",
        "",
        "## Important Calibration Note",
        "",
        "The CSVs include geometry-based weight proxy values, but there are no",
        "weighed strawberries yet. Treat those values as uncalibrated size proxies,",
        "not validated gram estimates.",
        "",
        "## Outputs",
        "",
        "- `per_box_depth_features.csv`: one row per selected track box",
        "- `track_depth_feature_summary.csv`: one row per strawberry track",
        "- `depth_pro_layer_summary.json`: run metadata",
        "- `depth_contact_sheets/`: visual QA sheets",
        "",
        "## Settings",
        "",
        f"- Selected boxes: {summary['selected_box_count']}",
        f"- Tracks: {summary['track_count']}",
        f"- Unique frames processed by Depth Pro: {summary['unique_depth_frames']}",
        f"- Device: `{summary['device']}`",
        f"- Depth model: `{summary['depth_model_name']}`",
        f"- Mask method: `{summary['mask_method']}`",
        f"- Calibration status: `{summary['calibration_status']}`",
        "",
        "## Track Sheets",
        "",
    ]
    for row in track_rows:
        track_id = int(row["track_id"])
        rel_path = f"depth_contact_sheets/track_{track_id:04d}_depth_sheet.png"
        lines.append(f"- [Track {track_id}]({rel_path})")
    (output_root / "DEPTH_PRO_LAYER_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_depth_layer(args: argparse.Namespace) -> dict[str, Any]:
    video_path = Path(args.video)
    tracks_csv = Path(args.tracks_csv)
    selected_boxes_csv = Path(args.selected_boxes_csv) if args.selected_boxes_csv else None
    output_root = Path(args.output_root)
    checkpoint = Path(args.checkpoint)

    selected_rows = load_or_select_boxes(
        tracks_csv=tracks_csv,
        selected_boxes_csv=selected_boxes_csv,
        boxes_per_track=args.boxes_per_track,
        random_seed=args.random_seed,
        tie_decimals=args.tie_decimals,
    )
    if args.max_boxes is not None:
        selected_rows = selected_rows[: args.max_boxes]
    if not selected_rows:
        raise ValueError("No selected boxes to process.")

    frames = load_video_frames(video_path, {int(row["frame_index"]) for row in selected_rows})
    device = resolve_device(args.device)
    print(f"Loading Depth Pro on {device} from {checkpoint}", flush=True)
    model, transform = load_depth_pro_model(checkpoint, device=device)

    depth_cache: dict[int, tuple[np.ndarray, float | None]] = {}
    output_root.mkdir(parents=True, exist_ok=True)
    depth_npy_dir = output_root / "depth_maps_npy"
    depth_preview_dir = output_root / "depth_previews"
    depth_npy_dir.mkdir(parents=True, exist_ok=True)
    depth_preview_dir.mkdir(parents=True, exist_ok=True)

    for index, frame_index in enumerate(sorted(frames), start=1):
        print(f"Depth Pro frame {index}/{len(frames)}: {frame_index}", flush=True)
        depth_m, focal_length_px = run_depth_pro_for_frame(frames[frame_index], model, transform)
        depth_cache[frame_index] = (depth_m, focal_length_px)
        np.save(depth_npy_dir / f"frame_{frame_index:06d}_depth_m.npy", depth_m)
        cv2.imwrite(str(depth_preview_dir / f"frame_{frame_index:06d}_depth_preview.png"), depth_preview(depth_m))

    per_box_rows = []
    for index, row in enumerate(selected_rows, start=1):
        frame_index = int(row["frame_index"])
        depth_m, focal_length_px = depth_cache[frame_index]
        features, _, _ = estimate_box_features(
            row=row,
            frame_bgr=frames[frame_index],
            depth_m=depth_m,
            focal_length_px=focal_length_px,
            density_g_per_cm3=args.density_g_per_cm3,
            thickness_ratio=args.thickness_ratio,
        )
        features["depth_map_path"] = str(depth_npy_dir / f"frame_{frame_index:06d}_depth_m.npy")
        features["depth_preview_path"] = str(depth_preview_dir / f"frame_{frame_index:06d}_depth_preview.png")
        per_box_rows.append(features)
        if index == 1 or index % 10 == 0 or index == len(selected_rows):
            print(f"Extracted masked depth features {index}/{len(selected_rows)}", flush=True)

    track_rows = aggregate_tracks(per_box_rows)
    write_rows(output_root / "per_box_depth_features.csv", per_box_rows)
    write_rows(output_root / "track_depth_feature_summary.csv", track_rows)
    sheet_paths = []
    if not args.skip_contact_sheets:
        sheet_paths = render_track_depth_sheets(output_root, per_box_rows, frames, depth_cache)

    summary = {
        "video": str(video_path),
        "tracks_csv": str(tracks_csv),
        "selected_boxes_csv": "" if selected_boxes_csv is None else str(selected_boxes_csv),
        "output_root": str(output_root),
        "selected_box_count": len(selected_rows),
        "track_count": len({int(row["track_id"]) for row in selected_rows}),
        "unique_depth_frames": len(frames),
        "device": str(device),
        "checkpoint": str(checkpoint),
        "depth_model_name": "apple/ml-depth-pro",
        "mask_method": "red_color_contour_refined",
        "boxes_per_track": args.boxes_per_track,
        "random_seed": args.random_seed,
        "tie_decimals": args.tie_decimals,
        "density_g_per_cm3": args.density_g_per_cm3,
        "thickness_ratio": args.thickness_ratio,
        "calibration_status": "uncalibrated_no_weighed_strawberries",
        "per_box_csv": str(output_root / "per_box_depth_features.csv"),
        "track_summary_csv": str(output_root / "track_depth_feature_summary.csv"),
        "contact_sheets": sheet_paths,
    }
    (output_root / "depth_pro_layer_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    write_index(output_root, summary, track_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(DEFAULT_VIDEO))
    parser.add_argument("--tracks-csv", default=str(DEFAULT_TRACKS))
    parser.add_argument("--selected-boxes-csv", default=str(DEFAULT_SELECTED_BOXES))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--boxes-per-track", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=20260816)
    parser.add_argument("--tie-decimals", type=int, default=6)
    parser.add_argument("--density-g-per-cm3", type=float, default=1.0)
    parser.add_argument("--thickness-ratio", type=float, default=0.75)
    parser.add_argument("--max-boxes", type=int, default=None)
    parser.add_argument("--skip-contact-sheets", action="store_true")
    args = parser.parse_args()
    summary = run_depth_layer(args)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
