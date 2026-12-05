"""Detect strawberries in a video and assign persistent track IDs.

This uses the existing YOLO detector frame by frame, then links detections with
a lightweight IoU tracker. It avoids requiring a new tracking dependency while
still producing a track_id for each strawberry across adjacent frames.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
from ultralytics import YOLO


DEFAULT_WEIGHTS = (
    "runs/detect/runs/yolo/roboflow_strawberry_oneclass_yolov8n/weights/best.pt"
)


@dataclass
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    last_frame_index: int
    missed_frames: int = 0


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.25, max_missed_frames: int = 8) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.tracks: list[Track] = []
        self.next_track_id = 1

    def update(
        self,
        detections: list[tuple[float, float, float, float]],
        frame_index: int,
    ) -> list[tuple[int, tuple[float, float, float, float]]]:
        assignments: list[tuple[int, tuple[float, float, float, float]]] = []
        used_track_ids: set[int] = set()

        for detection in detections:
            best_track: Track | None = None
            best_iou = 0.0
            for track in self.tracks:
                if track.track_id in used_track_ids:
                    continue
                iou = box_iou(track.box, detection)
                if iou > best_iou:
                    best_iou = iou
                    best_track = track

            if best_track is not None and best_iou >= self.iou_threshold:
                best_track.box = detection
                best_track.last_frame_index = frame_index
                best_track.missed_frames = 0
                used_track_ids.add(best_track.track_id)
                assignments.append((best_track.track_id, detection))
            else:
                track = Track(
                    track_id=self.next_track_id,
                    box=detection,
                    last_frame_index=frame_index,
                )
                self.next_track_id += 1
                self.tracks.append(track)
                used_track_ids.add(track.track_id)
                assignments.append((track.track_id, detection))

        for track in self.tracks:
            if track.track_id not in used_track_ids:
                track.missed_frames += 1

        self.tracks = [
            track for track in self.tracks
            if track.missed_frames <= self.max_missed_frames
        ]
        return assignments


def draw_track(frame, track_id: int, box: tuple[float, float, float, float], confidence: float) -> None:
    x1, y1, x2, y2 = [int(value) for value in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 80), 2)
    label = f"strawberry #{track_id} {confidence:.2f}"
    cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 80), 2)


def track_video(
    video_path: Path,
    weights_path: Path,
    output_csv: Path,
    annotated_video_path: Path | None,
    conf: float,
    imgsz: int,
    every_n_frames: int,
    iou_threshold: float,
    max_missed_frames: int,
) -> None:
    model = YOLO(str(weights_path))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if annotated_video_path:
        annotated_video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(annotated_video_path), fourcc, fps / every_n_frames, (width, height))

    tracker = IoUTracker(iou_threshold=iou_threshold, max_missed_frames=max_missed_frames)
    rows: list[dict[str, str | int | float]] = []
    frame_index = 0
    processed_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % every_n_frames != 0:
            frame_index += 1
            continue

        result = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        detections: list[tuple[float, float, float, float]] = []
        confidences: list[float] = []
        if result.boxes is not None:
            for box in result.boxes:
                xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
                detections.append(xyxy)
                confidences.append(float(box.conf[0].item()))

        assignments = tracker.update(detections, frame_index=frame_index)
        for detection_index, (track_id, box) in enumerate(assignments):
            confidence = confidences[detection_index]
            x1, y1, x2, y2 = box
            rows.append(
                {
                    "video_path": str(video_path),
                    "frame_index": frame_index,
                    "processed_frame_index": processed_index,
                    "timestamp_seconds": frame_index / fps,
                    "track_id": track_id,
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
            if writer:
                draw_track(frame, track_id, box, confidence)

        if writer:
            writer.write(frame)
        frame_index += 1
        processed_index += 1

    capture.release()
    if writer:
        writer.release()

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "video_path",
            "frame_index",
            "processed_frame_index",
            "timestamp_seconds",
            "track_id",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
        writer_csv = csv.DictWriter(file, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    print(f"Saved {len(rows)} tracked detections to {output_csv}")
    if annotated_video_path:
        print(f"Saved annotated tracking video to {annotated_video_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and track strawberries in a video.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-csv", default="runs/weight_estimation/tracking/strawberry_tracks.csv")
    parser.add_argument("--annotated-video", default="runs/weight_estimation/tracking/strawberry_tracks_annotated.mp4")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--every-n-frames", type=int, default=1)
    parser.add_argument("--iou-threshold", type=float, default=0.25)
    parser.add_argument("--max-missed-frames", type=int, default=8)
    args = parser.parse_args()

    track_video(
        video_path=Path(args.video),
        weights_path=Path(args.weights),
        output_csv=Path(args.output_csv),
        annotated_video_path=Path(args.annotated_video) if args.annotated_video else None,
        conf=args.conf,
        imgsz=args.imgsz,
        every_n_frames=args.every_n_frames,
        iou_threshold=args.iou_threshold,
        max_missed_frames=args.max_missed_frames,
    )


if __name__ == "__main__":
    main()

