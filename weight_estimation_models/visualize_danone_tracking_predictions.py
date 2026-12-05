"""Render visual tracking predictions on the Danone strawberry video.

This is intentionally separate from the metric evaluator: it writes annotated
MP4 files so the detector/tracker behavior can be inspected by eye.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO


DEFAULT_VIDEO = "datasets/Danaone Data/google_photos_extracted/PXL_20260427_161805869.LS.mp4"
DEFAULT_OUTPUT = "runs/evaluation/danone_project16_detector_tracker/visual_tracking_outputs"
DEFAULT_MODELS = {
    "best_may18": "detection_models/model_versions/best_may18.pt",
    "best_june11": "detection_models/model_versions/best_june11.pt",
    "best_june21_from_best_may18_clean_quick": (
        "detection_models/model_versions/best_june21_from_best_may18_clean_quick.pt"
    ),
    "best_june21_from_best_june11_clean_quick": (
        "detection_models/model_versions/best_june21_from_best_june11_clean_quick.pt"
    ),
}


def draw_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(text_h + 6, y)
    cv2.rectangle(frame, (x, y - text_h - baseline - 6), (x + text_w + 8, y + baseline), color, -1)
    cv2.putText(frame, text, (x + 4, y - 5), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_box(
    frame,
    box: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = [int(round(value)) for value in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    draw_label(frame, label, x1, y1 - 4, color)


def read_video_info(video_path: Path) -> tuple[float, int, int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return fps, width, height, frame_count


def open_writer(path: Path, fps: float, width: int, height: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create annotated video: {path}")
    return writer


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["frame_index", "tracker", "track_id", "confidence", "x1", "y1", "x2", "y2"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def render_ultralytics_tracker(
    model: YOLO,
    video_path: Path,
    output_video: Path,
    output_csv: Path,
    tracker_name: str,
    frame_limit: int,
    conf: float,
    imgsz: int,
) -> None:
    tracker_yaml = "bytetrack.yaml" if tracker_name == "bytetrack" else "botsort.yaml"
    fps, width, height, frame_count = read_video_info(video_path)
    max_frames = min(frame_limit, frame_count)
    writer = open_writer(output_video, fps, width, height)
    capture = cv2.VideoCapture(str(video_path))
    rows: list[dict[str, Any]] = []

    for frame_index in range(max_frames):
        ok, frame = capture.read()
        if not ok:
            break
        result = model.track(
            frame,
            persist=True,
            tracker=tracker_yaml,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )[0]
        annotated = result.plot()
        draw_label(annotated, f"{output_video.stem} frame {frame_index + 1}/{max_frames}", 12, 28, (30, 30, 30))
        writer.write(annotated)
        if result.boxes is None:
            continue
        for box in result.boxes:
            if box.id is None:
                continue
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            rows.append(
                {
                    "frame_index": frame_index,
                    "tracker": tracker_name,
                    "track_id": int(box.id[0].item()),
                    "confidence": float(box.conf[0].item()) if box.conf is not None else "",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    capture.release()
    writer.release()
    write_rows(output_csv, rows)
    print(f"Saved {tracker_name} video: {output_video}")
    print(f"Saved {tracker_name} predictions: {output_csv} ({len(rows)} rows)")


def render_deepsort_tracker(
    model: YOLO,
    video_path: Path,
    output_video: Path,
    output_csv: Path,
    frame_limit: int,
    conf: float,
    imgsz: int,
    max_age: int,
) -> None:
    from deep_sort_realtime.deepsort_tracker import DeepSort

    fps, width, height, frame_count = read_video_info(video_path)
    max_frames = min(frame_limit, frame_count)
    writer = open_writer(output_video, fps, width, height)
    capture = cv2.VideoCapture(str(video_path))
    tracker = DeepSort(max_age=max_age)
    rows: list[dict[str, Any]] = []

    for frame_index in range(max_frames):
        ok, frame = capture.read()
        if not ok:
            break
        result = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                confidence = float(box.conf[0].item())
                detections.append(([x1, y1, x2 - x1, y2 - y1], confidence, "strawberry"))

        tracks = tracker.update_tracks(detections, frame=frame)
        annotated = frame.copy()
        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = [float(value) for value in track.to_ltrb()]
            confidence = getattr(track, "det_conf", None)
            label = f"strawberry {track.track_id}"
            if confidence is not None:
                label += f" {float(confidence):.2f}"
            draw_box(annotated, (x1, y1, x2, y2), label, (0, 180, 255))
            rows.append(
                {
                    "frame_index": frame_index,
                    "tracker": "deepsort",
                    "track_id": int(track.track_id),
                    "confidence": float(confidence) if confidence is not None else "",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

        draw_label(annotated, f"{output_video.stem} frame {frame_index + 1}/{max_frames}", 12, 28, (30, 30, 30))
        writer.write(annotated)

    capture.release()
    writer.release()
    write_rows(output_csv, rows)
    print(f"Saved deepsort video: {output_video}")
    print(f"Saved deepsort predictions: {output_csv} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Danone tracking prediction videos.")
    parser.add_argument("--video", default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--frame-limit", type=int, default=347)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--deep-sort-max-age", type=int, default=8)
    parser.add_argument(
        "--model-names",
        nargs="+",
        choices=sorted(DEFAULT_MODELS),
        default=sorted(DEFAULT_MODELS),
    )
    parser.add_argument(
        "--trackers",
        nargs="+",
        choices=["bytetrack", "botsort", "deepsort"],
        default=["bytetrack", "botsort", "deepsort"],
    )
    args = parser.parse_args()

    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    selected_models = {name: DEFAULT_MODELS[name] for name in args.model_names}
    for model_name, weights in selected_models.items():
        print(f"\n=== Rendering {model_name} ===")
        model = YOLO(weights)
        for tracker_name in args.trackers:
            output_video = output_dir / f"{model_name}_{tracker_name}_first_{args.frame_limit}_frames.mp4"
            output_csv = output_dir / f"{model_name}_{tracker_name}_first_{args.frame_limit}_frames.csv"
            if tracker_name in {"bytetrack", "botsort"}:
                render_ultralytics_tracker(
                    model,
                    video_path,
                    output_video,
                    output_csv,
                    tracker_name,
                    args.frame_limit,
                    args.conf,
                    args.imgsz,
                )
            else:
                render_deepsort_tracker(
                    model,
                    video_path,
                    output_video,
                    output_csv,
                    args.frame_limit,
                    args.conf,
                    args.imgsz,
                    args.deep_sort_max_age,
                )


if __name__ == "__main__":
    main()
