"""Visual mask experiment for selected strawberry tracker boxes.

For each BoT-SORT track, this selects the top-confidence tracked boxes and
renders candidate masks:

1. raw YOLO/track box
2. red-color mask
3. red-color + contour-refined mask
4. GrabCut initialized with YOLO box and red-color foreground hints
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/strawberry_mask_visual_experiment/yolov8n_epoch12_botsort_best_f1_top3"
)

PANEL_WIDTH = 300
PANEL_HEIGHT = 250
HEADER_HEIGHT = 36
FOOTER_HEIGHT = 28
CELL_PAD = 8

MASK_COLORS = {
    "raw_box": (70, 210, 255),
    "red_color": (60, 80, 255),
    "red_contour": (60, 220, 120),
    "grabcut_red_hints": (200, 90, 255),
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_box(row: dict[str, Any]) -> tuple[float, float, float, float]:
    return tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))


def clamp_box(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    margin_fraction: float = 0.0,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    margin_x = box_w * margin_fraction
    margin_y = box_h * margin_fraction
    left = int(np.floor(max(0.0, x1 - margin_x)))
    top = int(np.floor(max(0.0, y1 - margin_y)))
    right = int(np.ceil(min(float(width), x2 + margin_x)))
    bottom = int(np.ceil(min(float(height), y2 + margin_y)))
    if right <= left:
        right = min(width, left + 1)
    if bottom <= top:
        bottom = min(height, top + 1)
    return left, top, right, bottom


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


def confidence_key(confidence: float, tie_decimals: int) -> float:
    return round(float(confidence), tie_decimals)


def select_top_boxes_for_track(
    rows: list[dict[str, Any]],
    k: int,
    rng: random.Random,
    tie_decimals: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(rows) <= k:
        selected = sorted(rows, key=lambda row: (-float(row["confidence"]), int(row["frame_index"])))
        return selected, {"cutoff_confidence_key": None, "above_cutoff": len(selected), "tied_at_cutoff": 0}

    sorted_rows = sorted(rows, key=lambda row: (-float(row["confidence"]), int(row["frame_index"])))
    cutoff = confidence_key(float(sorted_rows[k - 1]["confidence"]), tie_decimals)
    above = [row for row in sorted_rows if confidence_key(float(row["confidence"]), tie_decimals) > cutoff]
    tied = [row for row in sorted_rows if confidence_key(float(row["confidence"]), tie_decimals) == cutoff]
    needed = k - len(above)
    tied_copy = list(tied)
    rng.shuffle(tied_copy)
    selected = above + tied_copy[:needed]
    selected = sorted(selected, key=lambda row: (-float(row["confidence"]), int(row["frame_index"])))
    return selected, {
        "cutoff_confidence_key": cutoff,
        "above_cutoff": len(above),
        "tied_at_cutoff": len(tied),
        "randomly_selected_from_tie": max(0, needed) if len(tied) > needed else 0,
    }


def red_color_mask(crop_bgr: np.ndarray) -> np.ndarray:
    if crop_bgr.size == 0:
        return np.zeros(crop_bgr.shape[:2], dtype=np.uint8)

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    hsv_red = (((hue <= 15) | (hue >= 165)) & (saturation >= 38) & (value >= 30))

    b, g, r = cv2.split(crop_bgr)
    rgb_red = (
        (r.astype(np.float32) >= 48)
        & (r.astype(np.float32) >= g.astype(np.float32) * 1.08)
        & (r.astype(np.float32) >= b.astype(np.float32) * 1.04)
        & ((r.astype(np.int16) - g.astype(np.int16)) >= 8)
    )

    mask = np.where(hsv_red | rgb_red, 255, 0).astype(np.uint8)
    return clean_mask(mask, crop_bgr.shape[:2], min_component_fraction=0.002, close_iterations=1)


def clean_mask(
    mask: np.ndarray,
    shape: tuple[int, int],
    min_component_fraction: float = 0.002,
    close_iterations: int = 1,
) -> np.ndarray:
    if mask.size == 0:
        return np.zeros(shape, dtype=np.uint8)
    height, width = shape
    kernel_size = 3 if min(height, width) < 80 else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8), 8)
    if num_labels <= 1:
        return cleaned
    min_area = max(8, int(height * width * min_component_fraction))
    keep = np.zeros_like(cleaned)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area:
            keep[labels == label] = 255
    return keep


def contour_refined_mask(crop_bgr: np.ndarray, base_mask: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    if base_mask.size == 0 or int(np.count_nonzero(base_mask)) == 0:
        return np.zeros(crop_bgr.shape[:2], dtype=np.uint8), []

    height, width = base_mask.shape
    contours, _ = cv2.findContours((base_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return base_mask.copy(), []

    center = np.array([width / 2.0, height / 2.0])
    max_distance = float(np.linalg.norm(center)) or 1.0
    scored = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < max(8.0, width * height * 0.002):
            continue
        moments = cv2.moments(contour)
        if moments["m00"]:
            centroid = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])
        else:
            points = contour.reshape(-1, 2)
            centroid = points.mean(axis=0)
        center_bonus = 1.0 - min(1.0, float(np.linalg.norm(centroid - center)) / max_distance)
        scored.append((area * (1.0 + 0.35 * center_bonus), area, contour))

    if not scored:
        return base_mask.copy(), contours

    scored.sort(key=lambda item: item[0], reverse=True)
    largest_area = scored[0][1]
    selected_contours = [item[2] for item in scored if item[1] >= max(10.0, largest_area * 0.18)]

    filled = np.zeros_like(base_mask)
    cv2.drawContours(filled, selected_contours, -1, 255, thickness=cv2.FILLED)
    edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0), 50, 140)
    edge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge_band = cv2.dilate(edges, edge_kernel, iterations=1)
    refined = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, edge_kernel, iterations=1)
    refined = np.where(cv2.dilate(base_mask, edge_kernel, iterations=1) > 0, refined, 0).astype(np.uint8)
    refined = clean_mask(refined, base_mask.shape, min_component_fraction=0.003, close_iterations=1)
    return refined, selected_contours


def grabcut_with_red_hints(
    frame_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    red_mask_inside_box: np.ndarray,
    margin_fraction: float = 0.35,
) -> np.ndarray:
    frame_height, frame_width = frame_bgr.shape[:2]
    crop_left, crop_top, crop_right, crop_bottom = clamp_box(box, frame_width, frame_height, margin_fraction)
    x1, y1, x2, y2 = clamp_box(box, frame_width, frame_height, 0.0)
    padded = frame_bgr[crop_top:crop_bottom, crop_left:crop_right]
    if padded.size == 0:
        return np.zeros((max(1, y2 - y1), max(1, x2 - x1)), dtype=np.uint8)

    rel_x1 = max(0, x1 - crop_left)
    rel_y1 = max(0, y1 - crop_top)
    rel_x2 = min(padded.shape[1], x2 - crop_left)
    rel_y2 = min(padded.shape[0], y2 - crop_top)
    if rel_x2 <= rel_x1 or rel_y2 <= rel_y1:
        return np.zeros((max(1, y2 - y1), max(1, x2 - x1)), dtype=np.uint8)

    grab_mask = np.full(padded.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
    grab_mask[:rel_y1, :] = cv2.GC_BGD
    grab_mask[rel_y2:, :] = cv2.GC_BGD
    grab_mask[:, :rel_x1] = cv2.GC_BGD
    grab_mask[:, rel_x2:] = cv2.GC_BGD
    grab_mask[rel_y1:rel_y2, rel_x1:rel_x2] = cv2.GC_PR_FGD

    if red_mask_inside_box.shape == (rel_y2 - rel_y1, rel_x2 - rel_x1):
        sure_fg = red_mask_inside_box > 0
        if int(np.count_nonzero(sure_fg)) >= 6:
            grab_mask[rel_y1:rel_y2, rel_x1:rel_x2][sure_fg] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(padded, grab_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return red_mask_inside_box.copy()

    output = np.where((grab_mask == cv2.GC_FGD) | (grab_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    inside = output[rel_y1:rel_y2, rel_x1:rel_x2]
    return clean_mask(inside, inside.shape, min_component_fraction=0.003, close_iterations=1)


def overlay_mask(
    crop_bgr: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.48,
    contours: list[np.ndarray] | None = None,
) -> np.ndarray:
    output = crop_bgr.copy()
    if mask.size and int(np.count_nonzero(mask)) > 0:
        color_layer = np.zeros_like(output)
        color_layer[:, :] = color
        mask_bool = mask > 0
        output[mask_bool] = cv2.addWeighted(output, 1.0 - alpha, color_layer, alpha, 0)[mask_bool]
    if contours:
        cv2.drawContours(output, contours, -1, (255, 255, 255), thickness=1)
    return output


def render_mask_cutout(
    crop_bgr: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    contours: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Show kept pixels in color and rejected pixels washed out."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    faded = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    faded = cv2.addWeighted(faded, 0.25, np.full_like(faded, 255), 0.75, 0)
    output = faded
    if mask.size and int(np.count_nonzero(mask)) > 0:
        mask_bool = mask > 0
        output[mask_bool] = crop_bgr[mask_bool]
        mask_contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, mask_contours, -1, color, thickness=2)
    if contours:
        cv2.drawContours(output, contours, -1, (255, 255, 255), thickness=1)
    return output


def make_context_panel(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    height, width = frame.shape[:2]
    left, top, right, bottom = clamp_box(box, width, height, margin_fraction=0.85)
    x1, y1, x2, y2 = clamp_box(box, width, height, 0.0)
    crop = frame[top:bottom, left:right].copy()
    cv2.rectangle(crop, (x1 - left, y1 - top), (x2 - left, y2 - top), (70, 210, 255), 2)
    return crop


def resize_to_canvas(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    if image.size == 0:
        return canvas
    image_height, image_width = image.shape[:2]
    scale = min(width / max(1, image_width), height / max(1, image_height))
    resized_width = max(1, int(round(image_width * scale)))
    resized_height = max(1, int(round(image_height * scale)))
    interpolation = cv2.INTER_NEAREST if scale > 2.0 else cv2.INTER_AREA
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


def draw_text(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    scale: float = 0.48,
    color: tuple[int, int, int] = (30, 30, 30),
    thickness: int = 1,
) -> None:
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def make_cell(image: np.ndarray, title: str, footer: str = "") -> np.ndarray:
    canvas = np.full((HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT, PANEL_WIDTH, 3), 255, dtype=np.uint8)
    draw_text(canvas, title, CELL_PAD, 23, scale=0.50, thickness=1)
    panel = resize_to_canvas(image, PANEL_WIDTH - 2 * CELL_PAD, PANEL_HEIGHT)
    canvas[HEADER_HEIGHT:HEADER_HEIGHT + PANEL_HEIGHT, CELL_PAD:PANEL_WIDTH - CELL_PAD] = panel
    if footer:
        draw_text(canvas, footer, CELL_PAD, HEADER_HEIGHT + PANEL_HEIGHT + 19, scale=0.42, color=(70, 70, 70))
    cv2.rectangle(canvas, (0, 0), (PANEL_WIDTH - 1, canvas.shape[0] - 1), (220, 220, 220), 1)
    return canvas


def mask_stats(mask: np.ndarray) -> dict[str, Any]:
    area = int(np.count_nonzero(mask))
    total = int(mask.size)
    ratio = float(area / total) if total else 0.0
    return {"mask_area_px": area, "mask_area_ratio": ratio}


def format_footer(stats: dict[str, Any]) -> str:
    return f"area {stats['mask_area_ratio']:.2f}"


def process_selection(row: dict[str, Any], frame: np.ndarray) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    frame_height, frame_width = frame.shape[:2]
    box = parse_box(row)
    left, top, right, bottom = clamp_box(box, frame_width, frame_height, margin_fraction=0.0)
    crop = frame[top:bottom, left:right].copy()
    if crop.size == 0:
        crop = np.zeros((1, 1, 3), dtype=np.uint8)

    raw = np.full(crop.shape[:2], 255, dtype=np.uint8)
    red = red_color_mask(crop)
    contour, contours = contour_refined_mask(crop, red)
    grabcut = grabcut_with_red_hints(frame, box, red)
    if grabcut.shape != crop.shape[:2]:
        grabcut = cv2.resize(grabcut, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)

    masks = [
        ("raw_box", "Raw YOLO box", raw, []),
        ("red_color", "Red-color mask", red, []),
        ("red_contour", "Red + contour", contour, contours),
        ("grabcut_red_hints", "GrabCut + red hints", grabcut, []),
    ]
    context = make_context_panel(frame, box)
    sample_title = f"Track {row['track_id']} rank {row['selection_rank']} | frame {row['frame_index']} | conf {float(row['confidence']):.3f}"
    panels = [make_cell(context, "Context", sample_title)]
    metric_rows = []
    for mask_name, title, mask, mask_contours in masks:
        stats = mask_stats(mask)
        cutout = render_mask_cutout(
            crop,
            mask,
            MASK_COLORS[mask_name],
            contours=mask_contours if mask_name == "red_contour" else None,
        )
        panels.append(make_cell(cutout, title, format_footer(stats)))
        metric_rows.append(
            {
                **row,
                "masker": mask_name,
                "mask_title": title,
                **stats,
            }
        )
    return panels, metric_rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sanitize_track_id(track_id: Any) -> str:
    return re.sub(r"[^0-9A-Za-z_-]+", "_", str(track_id))


def write_index(output_root: Path, summary: dict[str, Any], selected_rows: list[dict[str, Any]]) -> None:
    tracks = sorted({int(row["track_id"]) for row in selected_rows})
    lines = [
        "# Strawberry Track Mask Visual Experiment",
        "",
        "This visual QA experiment compares four mask candidates for selected",
        "detections from the final YOLOv8n epoch 12 + BoT-SORT Best F1 tracker output.",
        "",
        "## Settings",
        "",
        f"- Tracks: {summary['track_count']}",
        f"- Selected boxes: {summary['selected_box_count']}",
        f"- Boxes per track: {summary['boxes_per_track']}",
        f"- Random seed: {summary['random_seed']}",
        f"- Tie precision: confidence rounded to {summary['tie_decimals']} decimals",
        f"- Video: `{summary['video']}`",
        f"- Tracks CSV: `{summary['tracks_csv']}`",
        "",
        "## Mask Candidates",
        "",
        "1. Raw YOLO/track box",
        "2. Red-color mask",
        "3. Red-color + contour-refined mask",
        "4. GrabCut initialized from the YOLO box plus red-color foreground hints",
        "",
        "## Contact Sheets",
        "",
    ]
    for track_id in tracks:
        filename = f"track_{int(track_id):04d}_mask_sheet.png"
        lines.append(f"- [Track {track_id}]({filename})")
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `selected_track_boxes.csv`: the exact top-confidence boxes selected per track",
            "- `mask_area_metrics.csv`: mask pixel areas and area ratios for each candidate masker",
            "- `mask_experiment_summary.json`: run metadata",
        ]
    )
    (output_root / "MASK_EXPERIMENT_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    video_path = Path(args.video)
    tracks_path = Path(args.tracks)
    output_root = Path(args.output_root)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not tracks_path.exists():
        raise FileNotFoundError(f"Tracks CSV not found: {tracks_path}")

    rows = read_csv_rows(tracks_path)
    for row in rows:
        row["frame_index"] = int(row["frame_index"])
        row["track_id"] = int(row["track_id"])
        row["confidence"] = float(row["confidence"])
        for key in ("x1", "y1", "x2", "y2"):
            row[key] = float(row[key])

    rng = random.Random(args.random_seed)
    rows_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_track[int(row["track_id"])].append(row)

    selected_rows: list[dict[str, Any]] = []
    tie_summaries: dict[str, dict[str, Any]] = {}
    for track_id in sorted(rows_by_track):
        selected, tie_info = select_top_boxes_for_track(
            rows_by_track[track_id],
            args.boxes_per_track,
            rng,
            args.tie_decimals,
        )
        tie_summaries[str(track_id)] = tie_info
        for rank, row in enumerate(selected, start=1):
            selected_row = dict(row)
            selected_row["selection_rank"] = rank
            selected_row["track_frame_count"] = len(rows_by_track[track_id])
            selected_row["tie_cutoff_confidence_key"] = tie_info["cutoff_confidence_key"]
            selected_row["tie_candidates_at_cutoff"] = tie_info["tied_at_cutoff"]
            selected_row["randomly_selected_from_tie"] = tie_info["randomly_selected_from_tie"]
            selected_rows.append(selected_row)

    selected_frame_indices = {int(row["frame_index"]) for row in selected_rows}
    frames = load_video_frames(video_path, selected_frame_indices)

    output_root.mkdir(parents=True, exist_ok=True)
    write_rows(output_root / "selected_track_boxes.csv", selected_rows)

    metric_rows: list[dict[str, Any]] = []
    for track_id in sorted(rows_by_track):
        track_selected = [row for row in selected_rows if int(row["track_id"]) == track_id]
        row_images = []
        for selected_row in sorted(track_selected, key=lambda item: int(item["selection_rank"])):
            panels, metrics = process_selection(selected_row, frames[int(selected_row["frame_index"])])
            row_images.append(np.hstack(panels))
            metric_rows.extend(metrics)
        sheet = np.vstack(row_images)
        output_path = output_root / f"track_{int(track_id):04d}_mask_sheet.png"
        cv2.imwrite(str(output_path), sheet)

    write_rows(output_root / "mask_area_metrics.csv", metric_rows)
    summary = {
        "video": str(video_path),
        "tracks_csv": str(tracks_path),
        "output_root": str(output_root),
        "track_count": len(rows_by_track),
        "input_track_rows": len(rows),
        "selected_box_count": len(selected_rows),
        "boxes_per_track": args.boxes_per_track,
        "random_seed": args.random_seed,
        "tie_decimals": args.tie_decimals,
        "selected_frames": len(selected_frame_indices),
        "maskers": ["raw_box", "red_color", "red_contour", "grabcut_red_hints"],
        "tie_summaries": tie_summaries,
    }
    (output_root / "mask_experiment_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    write_index(output_root, summary, selected_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(DEFAULT_VIDEO))
    parser.add_argument("--tracks", default=str(DEFAULT_TRACKS))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--boxes-per-track", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=20260816)
    parser.add_argument("--tie-decimals", type=int, default=6)
    args = parser.parse_args()
    summary = run_experiment(args)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
