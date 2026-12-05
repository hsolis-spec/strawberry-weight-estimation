"""Run a Depth Anything-style relative depth model on extracted frames.

This script uses Hugging Face Transformers when installed. The current local
environment may not have `transformers`, so imports happen inside `main()` and
the error message explains what to install.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from depth_metadata_schema import FrameDepthMetadata, save_json


DEFAULT_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in IMAGE_EXTENSIONS else []
    return sorted(path for path in input_path.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def extract_video_frames_for_depth(video_path: Path, output_dir: Path, every_n_frames: int) -> list[dict[str, str | int | float]]:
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
            frame_path = output_dir / f"{video_path.stem}_frame_{saved_index:06d}.jpg"
            cv2.imwrite(str(frame_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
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


def normalize_depth_for_preview(depth: np.ndarray) -> np.ndarray:
    depth_min = float(np.nanmin(depth))
    depth_max = float(np.nanmax(depth))
    if depth_max <= depth_min:
        return np.zeros(depth.shape, dtype=np.uint8)
    normalized = (depth - depth_min) / (depth_max - depth_min)
    return (normalized * 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate relative depth maps for frame images.")
    parser.add_argument("--input", default="runs/weight_estimation/frames")
    parser.add_argument("--output-dir", default="runs/weight_estimation/depth_maps")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--cache-dir", default="weight_estimation_models/model_cache")
    parser.add_argument("--local-files-only", action="store_true", help="Use only model files already in cache.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--metadata-json", default="runs/weight_estimation/depth_maps/depth_metadata.json")
    parser.add_argument("--every-n-frames", type=int, default=1, help="For video input, process every Nth frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit for smoke tests.")
    args = parser.parse_args()

    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    except ImportError as error:
        raise SystemExit(
            "Missing dependency: transformers. Install it with:\n"
            "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m pip install transformers\n"
            "Then rerun this script."
        ) from error

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    processor = AutoImageProcessor.from_pretrained(
        args.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForDepthEstimation.from_pretrained(
        args.model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    ).to(device)
    model.eval()

    output_dir = Path(args.output_dir)
    npy_dir = output_dir / "npy"
    preview_dir = output_dir / "preview"
    npy_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    metadata: list[FrameDepthMetadata] = []
    input_path = Path(args.input)
    frame_manifest: list[dict[str, str | int | float]] = []
    if input_path.is_file() and input_path.suffix.lower() in VIDEO_EXTENSIONS:
        frame_dir = output_dir / "extracted_video_frames" / input_path.stem
        frame_manifest = extract_video_frames_for_depth(input_path, frame_dir, every_n_frames=args.every_n_frames)
        images = [Path(row["frame_path"]) for row in frame_manifest]
    else:
        images = collect_images(input_path)

    if not images:
        raise SystemExit(f"No processable images/video frames found under {args.input}")
    if args.max_frames is not None:
        images = images[: args.max_frames]

    frame_lookup = {row["frame_path"]: row for row in frame_manifest}
    for frame_index, image_path in enumerate(images):
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            prediction = F.interpolate(
                outputs.predicted_depth.unsqueeze(1),
                size=image.size[::-1],
                mode="bicubic",
                align_corners=False,
            )

        depth = prediction.squeeze().detach().cpu().numpy().astype(np.float32)
        stem = f"{image_path.stem}_relative_depth"
        npy_path = npy_dir / f"{stem}.npy"
        preview_path = preview_dir / f"{stem}.png"
        np.save(npy_path, depth)
        cv2.imwrite(str(preview_path), normalize_depth_for_preview(depth))

        metadata.append(
            FrameDepthMetadata(
                frame_path=str(image_path),
                frame_index=int(frame_lookup.get(str(image_path), {}).get("frame_index", frame_index)),
                timestamp_seconds=(
                    float(frame_lookup[str(image_path)]["timestamp_seconds"])
                    if str(image_path) in frame_lookup and frame_lookup[str(image_path)]["timestamp_seconds"] != ""
                    else None
                ),
                relative_depth_path=str(npy_path),
                depth_model_name=args.model_id,
                notes="Relative monocular depth, not metric depth.",
            )
        )
        print(f"{frame_index + 1}/{len(images)} saved {npy_path}")

    save_json(metadata, Path(args.metadata_json))
    print(f"Saved depth metadata to {args.metadata_json}")


if __name__ == "__main__":
    main()
