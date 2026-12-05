"""Run Apple's Depth Pro metric monocular depth model on images or video.

Depth Pro predicts metric depth in meters and a focal length estimate from a
single RGB image. This script keeps it as a separate model option from the
Depth Anything relative-depth workflow so both approaches can be compared.

Recommended interpreter:

    weight_estimation_models/depth_pro_env/bin/python \
      weight_estimation_models/run_depth_pro_metric_depth.py --input path/to/video.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from depth_metadata_schema import FrameDepthMetadata, save_json


DEFAULT_VENDOR_ROOT = Path("weight_estimation_models/depth_pro_vendor/ml-depth-pro")
DEFAULT_CHECKPOINT = DEFAULT_VENDOR_ROOT / "checkpoints/depth_pro.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in IMAGE_EXTENSIONS else []
    return sorted(path for path in input_path.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)


def extract_video_frames_for_depth(
    video_path: Path,
    output_dir: Path,
    every_n_frames: int,
) -> list[dict[str, str | int | float]]:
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


def normalize_metric_depth_for_preview(depth_m: np.ndarray) -> np.ndarray:
    """Make a viewable depth preview without changing the saved metric data."""
    finite = depth_m[np.isfinite(depth_m)]
    if finite.size == 0:
        return np.zeros(depth_m.shape, dtype=np.uint8)
    near = float(np.percentile(finite, 2))
    far = float(np.percentile(finite, 98))
    if far <= near:
        return np.zeros(depth_m.shape, dtype=np.uint8)
    clipped = np.clip(depth_m, near, far)
    normalized = (clipped - near) / (far - near)
    # Invert so nearer objects appear brighter.
    return ((1.0 - normalized) * 255).astype(np.uint8)


def scalar_float(value: Any) -> float | None:
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.size == 0:
        return None
    return float(array.reshape(-1)[0])


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate metric Depth Pro maps for images or video.")
    parser.add_argument("--input", default="runs/weight_estimation/frames")
    parser.add_argument("--output-dir", default="runs/weight_estimation/depth_pro_metric_depth")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--metadata-json", default=None)
    parser.add_argument("--every-n-frames", type=int, default=1, help="For video input, process every Nth frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit for smoke tests.")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(
            f"Depth Pro checkpoint not found at {checkpoint}. Download it with:\n"
            "cd weight_estimation_models/depth_pro_vendor/ml-depth-pro\n"
            "curl -L https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt "
            "-o checkpoints/depth_pro.pt"
        )

    try:
        import depth_pro
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    except ImportError as error:
        raise SystemExit(
            "Depth Pro is not installed in this Python environment. Use:\n"
            "weight_estimation_models/depth_pro_env/bin/python "
            "weight_estimation_models/run_depth_pro_metric_depth.py ..."
        ) from error

    device = resolve_device(args.device)
    config = DEFAULT_MONODEPTH_CONFIG_DICT
    config.checkpoint_uri = str(checkpoint)
    model, transform = depth_pro.create_model_and_transforms(config=config, device=device)
    model.eval()

    output_dir = Path(args.output_dir)
    npy_dir = output_dir / "npy_meters"
    preview_dir = output_dir / "preview"
    npy_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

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
    metadata: list[FrameDepthMetadata] = []
    for index, image_path in enumerate(images):
        image, _, f_px = depth_pro.load_rgb(image_path)
        image_tensor = transform(image)

        with torch.no_grad():
            prediction = model.infer(image_tensor, f_px=f_px)

        depth_m = prediction["depth"].detach().cpu().numpy().astype(np.float32)
        focal_length_px = scalar_float(prediction.get("focallength_px"))

        stem = f"{image_path.stem}_depth_pro_metric"
        npy_path = npy_dir / f"{stem}.npy"
        preview_path = preview_dir / f"{stem}.png"
        np.save(npy_path, depth_m)
        cv2.imwrite(str(preview_path), normalize_metric_depth_for_preview(depth_m))

        lookup = frame_lookup.get(str(image_path), {})
        metadata.append(
            FrameDepthMetadata(
                frame_path=str(image_path),
                frame_index=int(lookup.get("frame_index", index)),
                timestamp_seconds=(
                    float(lookup["timestamp_seconds"])
                    if lookup.get("timestamp_seconds") not in ("", None)
                    else None
                ),
                metric_depth_path=str(npy_path),
                depth_model_name="apple/ml-depth-pro",
                focallength_px=focal_length_px,
                depth_units="meters",
                notes="Depth Pro monocular metric depth. Validate scale on farm videos with a known reference.",
            )
        )
        print(f"{index + 1}/{len(images)} saved {npy_path}; focal_length_px={focal_length_px}")

    metadata_json = Path(args.metadata_json) if args.metadata_json else output_dir / "depth_pro_metadata.json"
    save_json(metadata, metadata_json)
    print(f"Saved Depth Pro metadata to {metadata_json}")


if __name__ == "__main__":
    main()
