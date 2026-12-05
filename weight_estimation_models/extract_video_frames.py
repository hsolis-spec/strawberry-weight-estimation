"""Extract high-quality still frames from field videos."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def find_videos(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in VIDEO_EXTENSIONS else []
    return sorted(path for path in input_path.rglob("*") if path.suffix.lower() in VIDEO_EXTENSIONS)


def extract_frames_from_video(
    video_path: Path,
    output_root: Path,
    every_n_frames: int = 30,
    image_ext: str = ".jpg",
    jpeg_quality: int = 100,
) -> list[dict[str, str | int | float]]:
    output_dir = output_root / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
    frame_index = 0
    saved_index = 0
    rows: list[dict[str, str | int | float]] = []

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index % every_n_frames == 0:
            frame_name = f"frame_{saved_index:06d}{image_ext}"
            frame_path = output_dir / frame_name
            if image_ext.lower() in {".jpg", ".jpeg"}:
                cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            else:
                cv2.imwrite(str(frame_path), frame)
            rows.append(
                {
                    "video_path": str(video_path),
                    "frame_path": str(frame_path),
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / fps if fps else "",
                }
            )
            saved_index += 1
        frame_index += 1

    capture.release()
    return rows


def write_manifest(rows: list[dict[str, str | int | float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["video_path", "frame_path", "frame_index", "timestamp_seconds"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from videos for detection/depth estimation.")
    parser.add_argument("--input", default="datasets/Danaone Data", help="Video file or folder containing videos.")
    parser.add_argument("--output-root", default="runs/weight_estimation/frames")
    parser.add_argument("--every-n-frames", type=int, default=30)
    parser.add_argument("--image-ext", default=".jpg", choices=[".jpg", ".png"])
    parser.add_argument("--jpeg-quality", type=int, default=100)
    parser.add_argument("--manifest", default="runs/weight_estimation/frames/frame_manifest.csv")
    args = parser.parse_args()

    videos = find_videos(Path(args.input))
    if not videos:
        raise SystemExit(f"No videos found under {args.input}")

    all_rows: list[dict[str, str | int | float]] = []
    for video in videos:
        rows = extract_frames_from_video(
            video_path=video,
            output_root=Path(args.output_root),
            every_n_frames=args.every_n_frames,
            image_ext=args.image_ext,
            jpeg_quality=args.jpeg_quality,
        )
        all_rows.extend(rows)
        print(f"{video}: saved {len(rows)} frames")

    write_manifest(all_rows, Path(args.manifest))
    print(f"Saved frame manifest to {args.manifest}")


if __name__ == "__main__":
    main()

