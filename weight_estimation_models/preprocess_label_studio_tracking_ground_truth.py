"""Preprocess Label Studio video tracking ground truth for detector/tracker eval.

This script keeps the raw Label Studio export intact and writes cleaned outputs:

- a cleaned Label Studio-style JSON with frames after `--max-frame` removed
- a flat CSV with one row per labeled box/keyframe
- a track summary CSV explaining each trim decision

The main cleanup handles a common Label Studio workaround: when an object leaves
the frame but the tool will not let the annotator end the track, the box may be
dragged to the top and left stationary. If a box is stationary for at least
`--stationary-frames` frame numbers, the script ends that object track at the
frame before the stationary run begins.
"""

from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2


def get_video_info(video_path: Path) -> tuple[int, int, float, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()
    return width, height, fps, frames


def percent_box_to_pixels(item: dict[str, Any], width: int, height: int) -> tuple[float, float, float, float]:
    x1 = float(item["x"]) / 100.0 * width
    y1 = float(item["y"]) / 100.0 * height
    x2 = x1 + float(item["width"]) / 100.0 * width
    y2 = y1 + float(item["height"]) / 100.0 * height
    return x1, y1, x2, y2


def box_max_delta(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return max(abs(left - right) for left, right in zip(a, b))


def center_y(box: tuple[float, float, float, float]) -> float:
    return (box[1] + box[3]) / 2.0


def find_stationary_trim(
    sequence: list[dict[str, Any]],
    width: int,
    height: int,
    max_frame: int,
    stationary_frames: int,
    stationary_tolerance_px: float,
    upward_jump_px: float,
) -> dict[str, Any]:
    """Return trim information for one track sequence."""
    if len(sequence) < 2:
        return {
            "trim_from_frame": None,
            "last_visible_frame": sequence[-1]["frame"] if sequence else None,
            "trim_reason": "",
        }

    sorted_sequence = sorted(sequence, key=lambda row: int(row["frame"]))
    # Label Studio may store the last parked box as a single keyframe even
    # though visually it remains in place until the end of the video. Add a
    # virtual end point for the stationary-run detector, but do not write it.
    if sorted_sequence and int(sorted_sequence[-1]["frame"]) < max_frame:
        virtual_end = deepcopy(sorted_sequence[-1])
        virtual_end["frame"] = max_frame
        sorted_sequence = sorted_sequence + [virtual_end]

    boxes = [percent_box_to_pixels(row, width, height) for row in sorted_sequence]

    run_start = 0
    for index in range(1, len(sorted_sequence)):
        if box_max_delta(boxes[index], boxes[index - 1]) <= stationary_tolerance_px:
            frame_span = int(sorted_sequence[index]["frame"]) - int(sorted_sequence[run_start]["frame"]) + 1
            if frame_span >= stationary_frames:
                trim_from_frame = int(sorted_sequence[run_start]["frame"])
                last_visible_frame = int(sorted_sequence[run_start - 1]["frame"]) if run_start > 0 else trim_from_frame - 1
                abrupt_upward_jump = False
                jump_pixels = 0.0
                if run_start > 0:
                    jump_pixels = center_y(boxes[run_start - 1]) - center_y(boxes[run_start])
                    abrupt_upward_jump = jump_pixels >= upward_jump_px
                reason = (
                    f"stationary_for_{frame_span}_frames_after_upward_jump_{jump_pixels:.1f}px"
                    if abrupt_upward_jump
                    else f"stationary_for_{frame_span}_frames"
                )
                return {
                    "trim_from_frame": trim_from_frame,
                    "last_visible_frame": last_visible_frame,
                    "trim_reason": reason,
                }
        else:
            run_start = index

    return {
        "trim_from_frame": None,
        "last_visible_frame": int(sorted_sequence[-1]["frame"]),
        "trim_reason": "",
    }


def write_flat_csv(
    rows: list[dict[str, Any]],
    output_csv: Path,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task_id",
        "source_video",
        "label_studio_track_id",
        "track_index",
        "label",
        "frame",
        "frame_zero_indexed",
        "time",
        "x_percent",
        "y_percent",
        "width_percent",
        "height_percent",
        "x1",
        "y1",
        "x2",
        "y2",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "task_id",
        "label_studio_track_id",
        "track_index",
        "label",
        "original_points",
        "kept_points",
        "original_first_frame",
        "original_last_frame",
        "kept_first_frame",
        "kept_last_frame",
        "trim_from_frame",
        "last_visible_frame",
        "trim_reason",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def preprocess(
    input_json: Path,
    video_path: Path,
    output_json: Path,
    output_csv: Path,
    summary_csv: Path,
    max_frame: int,
    stationary_frames: int,
    stationary_tolerance_px: float,
    upward_jump_px: float,
) -> None:
    width, height, fps, video_frames = get_video_info(video_path)
    payload = json.loads(input_json.read_text(encoding="utf-8"))
    cleaned = deepcopy(payload)

    flat_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    track_index = 0

    for task, cleaned_task in zip(payload, cleaned):
        task_id = task.get("id")
        source_video = task.get("data", {}).get("video", str(video_path))
        annotations = task.get("annotations", [])
        cleaned_annotations = cleaned_task.get("annotations", [])
        for annotation, cleaned_annotation in zip(annotations, cleaned_annotations):
            results = annotation.get("result", [])
            cleaned_results = cleaned_annotation.get("result", [])
            for result, cleaned_result in zip(results, cleaned_results):
                if result.get("type") != "videorectangle":
                    continue
                value = result.get("value", {})
                sequence = sorted(value.get("sequence", []), key=lambda row: int(row["frame"]))
                labels = value.get("labels", [])
                label = labels[0] if labels else "object"
                track_id = result.get("id", f"track_{track_index}")
                track_index += 1

                original_frames = [int(row["frame"]) for row in sequence]
                sequence = [row for row in sequence if int(row["frame"]) <= max_frame]
                trim = find_stationary_trim(
                    sequence=sequence,
                    width=width,
                    height=height,
                    max_frame=max_frame,
                    stationary_frames=stationary_frames,
                    stationary_tolerance_px=stationary_tolerance_px,
                    upward_jump_px=upward_jump_px,
                )
                trim_from_frame = trim["trim_from_frame"]
                if trim_from_frame is not None:
                    sequence = [row for row in sequence if int(row["frame"]) < trim_from_frame]

                kept_frames = [int(row["frame"]) for row in sequence]
                cleaned_value = cleaned_result.setdefault("value", {})
                cleaned_value["framesCount"] = max_frame
                cleaned_value["duration"] = max_frame / fps if fps else value.get("duration")
                cleaned_value["sequence"] = sequence

                summary_rows.append(
                    {
                        "task_id": task_id,
                        "label_studio_track_id": track_id,
                        "track_index": track_index - 1,
                        "label": label,
                        "original_points": len(original_frames),
                        "kept_points": len(kept_frames),
                        "original_first_frame": min(original_frames) if original_frames else "",
                        "original_last_frame": max(original_frames) if original_frames else "",
                        "kept_first_frame": min(kept_frames) if kept_frames else "",
                        "kept_last_frame": max(kept_frames) if kept_frames else "",
                        "trim_from_frame": trim_from_frame if trim_from_frame is not None else "",
                        "last_visible_frame": trim["last_visible_frame"] if trim["last_visible_frame"] is not None else "",
                        "trim_reason": trim["trim_reason"],
                    }
                )

                for row in sequence:
                    x1, y1, x2, y2 = percent_box_to_pixels(row, width, height)
                    frame = int(row["frame"])
                    flat_rows.append(
                        {
                            "task_id": task_id,
                            "source_video": source_video,
                            "label_studio_track_id": track_id,
                            "track_index": track_index - 1,
                            "label": label,
                            "frame": frame,
                            "frame_zero_indexed": frame - 1,
                            "time": row.get("time", frame / fps if fps else ""),
                            "x_percent": row.get("x"),
                            "y_percent": row.get("y"),
                            "width_percent": row.get("width"),
                            "height_percent": row.get("height"),
                            "x1": round(x1, 3),
                            "y1": round(y1, 3),
                            "x2": round(x2, 3),
                            "y2": round(y2, 3),
                        }
                    )

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    write_flat_csv(flat_rows, output_csv)
    write_summary_csv(summary_rows, summary_csv)

    print(f"Video: {video_path}")
    print(f"Video metadata: {width}x{height}, fps={fps:.6f}, frames={video_frames}")
    print(f"Max labeled/evaluation frame: {max_frame}")
    print(f"Tracks processed: {len(summary_rows)}")
    print(f"Flat box rows kept: {len(flat_rows)}")
    print(f"Tracks trimmed as no longer visible: {sum(1 for row in summary_rows if row['trim_from_frame'] != '')}")
    print(f"Saved cleaned JSON to {output_json}")
    print(f"Saved flat ground truth CSV to {output_csv}")
    print(f"Saved track summary CSV to {summary_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Label Studio video tracking ground truth.")
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output-json", default="datasets/Danaone Data/project-16-cleaned-through-frame-347.json")
    parser.add_argument("--output-csv", default="datasets/Danaone Data/project-16-cleaned-ground-truth.csv")
    parser.add_argument("--summary-csv", default="datasets/Danaone Data/project-16-cleaned-track-summary.csv")
    parser.add_argument("--max-frame", type=int, default=347)
    parser.add_argument("--stationary-frames", type=int, default=20)
    parser.add_argument("--stationary-tolerance-px", type=float, default=1.0)
    parser.add_argument("--upward-jump-px", type=float, default=45.0)
    args = parser.parse_args()

    preprocess(
        input_json=Path(args.input_json),
        video_path=Path(args.video),
        output_json=Path(args.output_json),
        output_csv=Path(args.output_csv),
        summary_csv=Path(args.summary_csv),
        max_frame=args.max_frame,
        stationary_frames=args.stationary_frames,
        stationary_tolerance_px=args.stationary_tolerance_px,
        upward_jump_px=args.upward_jump_px,
    )


if __name__ == "__main__":
    main()
