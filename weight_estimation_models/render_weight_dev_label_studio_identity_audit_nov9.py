"""Render 14 independent Label Studio tracks with neutral temporal IDs."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from statistics import median
import sys
from typing import Any

import av
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.export_weight_dev_manual_tracks_label_studio_nov9 import (
    DEFAULT_DB,
    FPS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    PROJECT_ID,
    SPREADSHEET_COLUMNS,
    interpolate_sequence,
    read_latest_completion,
    trim_parked_endpoint,
)


DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "label_studio_data/weight_dev_manual_tracks_nov8/identity_audit_nov9"
)
SOURCE_VIDEO = (
    PROJECT_ROOT
    / "label_studio_data/weight_dev_manual_tracks_nov8/videos"
    / "PXL_20261024_211735194_rec709_sdr_manual_tracking.mp4"
)
VIDEO_ID = "PXL_20261024_211735194"
TRACK_ID_BASE = 9000

# Bright BGR colors that remain legible over foliage and fruit.
COLORS = (
    (36, 255, 255),
    (255, 190, 50),
    (70, 220, 70),
    (255, 90, 220),
    (50, 165, 255),
    (230, 230, 60),
    (255, 120, 80),
    (80, 255, 180),
    (200, 130, 255),
    (255, 210, 120),
    (100, 210, 255),
    (180, 255, 80),
    (255, 110, 110),
    (120, 170, 255),
)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rectangles_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    padding: int = 4,
) -> bool:
    return not (
        first[2] + padding < second[0]
        or second[2] + padding < first[0]
        or first[3] + padding < second[1]
        or second[3] + padding < first[1]
    )


def place_label_rectangle(
    box: tuple[int, int, int, int],
    label_width: int,
    label_height: int,
    frame_width: int,
    frame_height: int,
    occupied: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    horizontal_positions = (x1, x2 - label_width)
    vertical_positions = (
        y1 - label_height - 4,
        y2 + 4,
        y1 - 2 * label_height - 10,
        y2 + label_height + 10,
    )
    candidates: list[tuple[int, int, int, int]] = []
    for top in vertical_positions:
        for left in horizontal_positions:
            left = max(0, min(frame_width - label_width, left))
            top = max(0, min(frame_height - label_height, top))
            candidates.append((left, top, left + label_width, top + label_height))
    for candidate in candidates:
        if not any(rectangles_overlap(candidate, previous) for previous in occupied):
            return candidate
    return candidates[0]


def build_independent_tracks(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for result in payload["annotation"]["result"]:
        if result.get("type") != "videorectangle":
            continue
        original_sequence = result["value"].get("sequence", [])
        sequence, parking_trim = trim_parked_endpoint(original_sequence)
        frames = interpolate_sequence(sequence)
        if not frames:
            continue
        first = frames[0]
        candidates.append(
            {
                "result_id": result["id"],
                "original_label": result["value"].get("labels", [""])[0],
                "frames": frames,
                "parking_trim": parking_trim,
                "sort_key": (
                    int(first["frame"]),
                    float(first["x"]),
                    float(first["y"]),
                    result["id"],
                ),
            }
        )

    candidates.sort(key=lambda candidate: candidate["sort_key"])
    per_frame_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    for audit_number, candidate in enumerate(candidates, start=1):
        track_label = f"LS{audit_number:03d}"
        track_id = TRACK_ID_BASE + audit_number
        widths: list[float] = []
        heights: list[float] = []
        frame_indices: list[int] = []
        for point in candidate["frames"]:
            frame_index = int(point["frame"]) - 1
            x = float(point["x"]) * FRAME_WIDTH / 100.0
            y = float(point["y"]) * FRAME_HEIGHT / 100.0
            width = float(point["width"]) * FRAME_WIDTH / 100.0
            height = float(point["height"]) * FRAME_HEIGHT / 100.0
            widths.append(width)
            heights.append(height)
            frame_indices.append(frame_index)
            per_frame_rows.append(
                {
                    "video_id": VIDEO_ID,
                    "track_id": track_id,
                    "track_label": track_label,
                    "frame_index": frame_index,
                    "time_seconds": frame_index / FPS,
                    "x1_px": x,
                    "y1_px": y,
                    "x2_px": x + width,
                    "y2_px": y + height,
                    "width_px": width,
                    "height_px": height,
                    "label_studio_result_id": candidate["result_id"],
                    "annotation_source": "label_studio_project_46_identity_audit",
                }
            )

        parking_excluded = candidate["parking_trim"] is not None
        summary_rows.append(
            {
                "video_id": VIDEO_ID,
                "track_id": track_id,
                "track_label": track_label,
                "start_frame_index": min(frame_indices),
                "end_frame_index": max(frame_indices),
                "start_time_seconds": min(frame_indices) / FPS,
                "end_time_seconds": max(frame_indices) / FPS,
                "unique_frame_count": len(set(frame_indices)),
                "max_confidence": "",
                "mean_confidence": "",
                "median_width_px": median(widths),
                "median_height_px": median(heights),
                "physical_berry_id": "",
                "other_video_track_label": "",
                "is_strawberry": 1,
                "is_assessable": "",
                "recorded_weight_g": "",
                "is_underripe": "",
                "abnormal_shape": "",
                "damaged_inedible": "",
                "discolored": "",
                "no_visible_defects": "",
                "quality_notes": "",
                "match_status": "manual_identity_pending",
                "match_notes": (
                    f"Project 46 annotation {payload['annotation']['id']}; "
                    f"independent Label Studio result {candidate['result_id']}; "
                    f"neutral temporal audit ID; physical identity pending; "
                    f"upper-right parking endpoint excluded={str(parking_excluded).lower()}"
                ),
            }
        )
        parking_trim = candidate["parking_trim"] or {}
        order_rows.append(
            {
                "audit_order": audit_number,
                "track_id": track_id,
                "track_label": track_label,
                "start_frame_index": min(frame_indices),
                "end_frame_index": max(frame_indices),
                "unique_frame_count": len(set(frame_indices)),
                "first_x_percent": candidate["sort_key"][1],
                "first_y_percent": candidate["sort_key"][2],
                "label_studio_result_id": candidate["result_id"],
                "original_untrusted_label": candidate["original_label"],
                "parking_endpoint_excluded": parking_excluded,
                "parking_frame_label_studio": parking_trim.get(
                    "parking_frame_label_studio", ""
                ),
            }
        )

    if len(summary_rows) != 14:
        raise RuntimeError(f"Expected 14 independent tracks, found {len(summary_rows)}")
    return per_frame_rows, summary_rows, order_rows


def render_video(
    source_video: Path,
    output_video: Path,
    per_frame_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    frame_tracks: dict[int, list[dict[str, Any]]] = {}
    for row in per_frame_rows:
        frame_tracks.setdefault(int(row["frame_index"]), []).append(row)

    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {source_video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (width, height) != (FRAME_WIDTH, FRAME_HEIGHT):
        raise RuntimeError(f"Unexpected video dimensions: {(width, height)}")

    container = av.open(str(output_video), mode="w")
    stream = container.add_stream(
        "libx264", rate=Fraction(fps).limit_denominator(1_000_000)
    )
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "18", "preset": "medium"}

    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        annotations: list[dict[str, Any]] = []
        for row in sorted(
            frame_tracks.get(frame_index, []),
            key=lambda item: (float(item["x1_px"]), float(item["y1_px"])),
        ):
            audit_number = int(row["track_label"][2:])
            color = COLORS[(audit_number - 1) % len(COLORS)]
            x1 = max(0, min(width - 1, round(float(row["x1_px"]))))
            y1 = max(0, min(height - 1, round(float(row["y1_px"]))))
            x2 = max(0, min(width - 1, round(float(row["x2_px"]))))
            y2 = max(0, min(height - 1, round(float(row["y2_px"]))))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
            annotations.append(
                {
                    "box": (x1, y1, x2, y2),
                    "color": color,
                    "label": row["track_label"],
                }
            )

        occupied_labels: list[tuple[int, int, int, int]] = []
        for annotation in annotations:
            x1, y1, x2, y2 = annotation["box"]
            color = annotation["color"]
            label = annotation["label"]
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.65
            text_thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(
                label, font, font_scale, text_thickness
            )
            label_width = text_width + 10
            label_height = text_height + baseline + 8
            label_rect = place_label_rectangle(
                (x1, y1, x2, y2),
                label_width,
                label_height,
                width,
                height,
                occupied_labels,
            )
            occupied_labels.append(label_rect)
            label_x1, label_y1, label_x2, label_y2 = label_rect
            cv2.rectangle(
                frame,
                (label_x1, label_y1),
                (label_x2, label_y2),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (label_x1 + 5, label_y1 + text_height + 3),
                font,
                font_scale,
                (0, 0, 0),
                text_thickness,
                cv2.LINE_AA,
            )
        video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
        for packet in stream.encode(video_frame):
            container.mux(packet)
        frame_index += 1

    for packet in stream.encode():
        container.mux(packet)
    container.close()
    capture.release()
    if frame_index != expected_frames:
        raise RuntimeError(
            f"Rendered {frame_index} frames but source reports {expected_frames}"
        )
    return {
        "frame_count": frame_index,
        "fps": fps,
        "width": width,
        "height": height,
        "audio_included": False,
        "encoding": "H.264, yuv420p, CRF 18",
    }


def run(db_path: Path, output_dir: Path, source_video: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = read_latest_completion(db_path, PROJECT_ID)
    per_frame_rows, summary_rows, order_rows = build_independent_tracks(payload)

    per_frame_path = output_dir / "independent_track_boxes_per_frame.csv"
    summary_path = output_dir / "independent_track_summary_for_numbers.csv"
    order_path = output_dir / "independent_track_order_manifest.csv"
    video_path = output_dir / "PXL_20261024_211735194_label_studio_identity_audit.mp4"
    write_csv(per_frame_path, per_frame_rows, list(per_frame_rows[0]))
    write_csv(summary_path, summary_rows, list(SPREADSHEET_COLUMNS))
    write_csv(order_path, order_rows, list(order_rows[0]))
    video_metadata = render_video(source_video, video_path, per_frame_rows)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_id": PROJECT_ID,
        "annotation_id": payload["annotation"]["id"],
        "source_video": str(source_video.resolve()),
        "ordering": "first frame, then left-to-right x, then y, then result ID",
        "independent_track_count": len(summary_rows),
        "per_frame_box_count": len(per_frame_rows),
        "physical_berry_ids_assigned": False,
        "audit_video": str(video_path.resolve()),
        "per_frame_csv": str(per_frame_path.resolve()),
        "summary_csv": str(summary_path.resolve()),
        "order_manifest_csv": str(order_path.resolve()),
        "video_metadata": video_metadata,
    }
    (output_dir / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--source-video", type=Path, default=SOURCE_VIDEO)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            run(args.db.resolve(), args.output_dir.resolve(), args.source_video.resolve()),
            indent=2,
        )
    )
