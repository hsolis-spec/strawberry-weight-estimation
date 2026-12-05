"""Compare ByteTrack, BoT-SORT, and DeepSORT on the same strawberry video.

All trackers use the same fine-tuned strawberry YOLOv8 detector by default.
ByteTrack and BoT-SORT run through Ultralytics. DeepSORT uses
`deep-sort-realtime` and receives YOLO detections frame by frame.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO


DEFAULT_WEIGHTS = (
    "runs/detect/runs/yolo/roboflow_strawberry_oneclass_yolov8n/weights/best.pt"
)


def write_rows(rows: list[dict[str, str | int | float]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "tracker",
        "video_path",
        "frame_index",
        "timestamp_seconds",
        "track_id",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_ultralytics_tracker(
    tracker_name: str,
    tracker_yaml: str,
    video_path: Path,
    weights_path: Path,
    output_csv: Path,
    annotated_dir: Path,
    conf: float,
    imgsz: int,
) -> None:
    video_path = video_path.resolve()
    weights_path = weights_path.resolve()
    output_csv = output_csv.resolve()
    annotated_dir = annotated_dir.resolve()

    model = YOLO(str(weights_path))
    results = model.track(
        source=str(video_path),
        tracker=tracker_yaml,
        conf=conf,
        imgsz=imgsz,
        persist=True,
        save=True,
        project=str(annotated_dir.parent),
        name=annotated_dir.name,
        exist_ok=True,
        verbose=False,
        stream=True,
    )

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.release()

    rows: list[dict[str, str | int | float]] = []
    for frame_index, result in enumerate(results):
        if result.boxes is None or result.boxes.id is None:
            continue
        for box in result.boxes:
            track_id = int(box.id[0].item()) if box.id is not None else -1
            x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
            confidence = float(box.conf[0].item())
            rows.append(
                {
                    "tracker": tracker_name,
                    "video_path": str(video_path),
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / fps,
                    "track_id": track_id,
                    "confidence": confidence,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    write_rows(rows, output_csv)
    print(f"{tracker_name}: saved {len(rows)} tracked detections to {output_csv}")


def run_deepsort(
    video_path: Path,
    weights_path: Path,
    output_csv: Path,
    annotated_video_path: Path,
    conf: float,
    imgsz: int,
    max_age: int,
) -> None:
    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError as error:
        raise SystemExit(
            "Missing dependency: deep-sort-realtime. Install it with:\n"
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m pip install deep-sort-realtime"
        ) from error

    model = YOLO(str(weights_path))
    tracker = DeepSort(max_age=max_age)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    annotated_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(annotated_video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    rows: list[dict[str, str | int | float]] = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        result = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                width_box = x2 - x1
                height_box = y2 - y1
                confidence = float(box.conf[0].item())
                detections.append(([x1, y1, width_box, height_box], confidence, "strawberry"))

        tracks = tracker.update_tracks(detections, frame=frame)
        for track in tracks:
            if not track.is_confirmed():
                continue
            x1, y1, x2, y2 = [float(value) for value in track.to_ltrb()]
            track_id = int(track.track_id)
            rows.append(
                {
                    "tracker": "deepsort",
                    "video_path": str(video_path),
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / fps,
                    "track_id": track_id,
                    "confidence": getattr(track, "det_conf", None) or "",
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (245, 180, 40), 2)
            cv2.putText(
                frame,
                f"strawberry #{track_id}",
                (int(x1), max(20, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 180, 40),
                2,
            )

        writer.write(frame)
        frame_index += 1

    capture.release()
    writer.release()
    write_rows(rows, output_csv)
    print(f"deepsort: saved {len(rows)} tracked detections to {output_csv}")
    print(f"deepsort: saved annotated video to {annotated_video_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare strawberry trackers on one video.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-root", default="runs/weight_estimation/tracker_comparison")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--deep-sort-max-age", type=int, default=30)
    parser.add_argument(
        "--trackers",
        nargs="+",
        default=["bytetrack", "botsort", "deepsort"],
        choices=["bytetrack", "botsort", "deepsort"],
    )
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    weights_path = Path(args.weights).resolve()
    output_root = Path(args.output_root).resolve()

    if "bytetrack" in args.trackers:
        run_ultralytics_tracker(
            tracker_name="bytetrack",
            tracker_yaml="bytetrack.yaml",
            video_path=video_path,
            weights_path=weights_path,
            output_csv=output_root / "bytetrack_tracks.csv",
            annotated_dir=output_root / "bytetrack_annotated",
            conf=args.conf,
            imgsz=args.imgsz,
        )

    if "botsort" in args.trackers:
        run_ultralytics_tracker(
            tracker_name="botsort",
            tracker_yaml="botsort.yaml",
            video_path=video_path,
            weights_path=weights_path,
            output_csv=output_root / "botsort_tracks.csv",
            annotated_dir=output_root / "botsort_annotated",
            conf=args.conf,
            imgsz=args.imgsz,
        )

    if "deepsort" in args.trackers:
        run_deepsort(
            video_path=video_path,
            weights_path=weights_path,
            output_csv=output_root / "deepsort_tracks.csv",
            annotated_video_path=output_root / "deepsort_annotated.mp4",
            conf=args.conf,
            imgsz=args.imgsz,
            max_age=args.deep_sort_max_age,
        )


if __name__ == "__main__":
    main()
