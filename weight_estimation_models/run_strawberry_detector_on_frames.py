"""Run the fine-tuned strawberry YOLO detector on frames or video files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO


DEFAULT_WEIGHTS = (
    "runs/detect/runs/yolo/roboflow_strawberry_oneclass_yolov8n/weights/best.pt"
)


def collect_sources(input_path: Path) -> list[Path]:
    image_video_exts = {".jpg", ".jpeg", ".png", ".bmp", ".mp4", ".mov", ".m4v", ".avi", ".mkv"}
    if input_path.is_file():
        return [input_path]
    return sorted(path for path in input_path.rglob("*") if path.suffix.lower() in image_video_exts)


def run_detector(
    source: Path,
    weights: Path,
    output_csv: Path,
    annotated_dir: Path | None = None,
    conf: float = 0.25,
    imgsz: int = 640,
) -> None:
    source = source.resolve()
    weights = weights.resolve()
    output_csv = output_csv.resolve()
    annotated_dir = annotated_dir.resolve() if annotated_dir else None

    model = YOLO(str(weights))
    rows: list[dict[str, str | int | float]] = []

    results = model.predict(
        source=str(source),
        conf=conf,
        imgsz=imgsz,
        save=annotated_dir is not None,
        project=str(annotated_dir.parent.resolve()) if annotated_dir else None,
        name=annotated_dir.name if annotated_dir else None,
        exist_ok=True,
        verbose=False,
    )

    for result in results:
        frame_path = str(result.path)
        if result.boxes is None:
            continue
        for box_index, box in enumerate(result.boxes):
            xyxy = box.xyxy[0].tolist()
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            rows.append(
                {
                    "source": str(source),
                    "frame_path": frame_path,
                    "box_index": box_index,
                    "class_id": class_id,
                    "class_name": model.names.get(class_id, str(class_id)),
                    "confidence": confidence,
                    "x1": xyxy[0],
                    "y1": xyxy[1],
                    "x2": xyxy[2],
                    "y2": xyxy[3],
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as file:
        fieldnames = ["source", "frame_path", "box_index", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} detections to {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run strawberry detector on video or extracted frames.")
    parser.add_argument("--input", default="runs/weight_estimation/frames")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-csv", default="runs/weight_estimation/detections/strawberry_detections.csv")
    parser.add_argument("--annotated-dir", default="runs/weight_estimation/detections/annotated")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    run_detector(
        source=Path(args.input),
        weights=Path(args.weights),
        output_csv=Path(args.output_csv),
        annotated_dir=Path(args.annotated_dir) if args.annotated_dir else None,
        conf=args.conf,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()
