"""Run VGGT on prepared multi-view strawberry observations.

VGGT estimates camera matrices and dense depth from the unmodified full frames.
Only points underneath the shared SAM2 masks are exported. Coordinates
remain in VGGT's native monocular scale until a separate calibration is fitted.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    export_point_cloud_ply,
    read_json,
    utc_now,
    write_json,
)


def import_vggt(vggt_repo: Path):
    if str(vggt_repo) not in sys.path:
        sys.path.insert(0, str(vggt_repo))
    try:
        from vggt.models.vggt import VGGT
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    except ImportError as exc:
        raise RuntimeError(
            f"Could not import VGGT from {vggt_repo}. Install its official environment first."
        ) from exc
    return VGGT, unproject_depth_map_to_point_map, load_and_preprocess_images, pose_encoding_to_extri_intri


def preprocess_masks(mask_paths: list[str], target_height: int, target_width: int) -> np.ndarray:
    """Match VGGT crop-mode geometry while padding masks with background zeros."""

    masks: list[np.ndarray] = []
    for mask_path in mask_paths:
        image = Image.open(mask_path).convert("L")
        width, height = image.size
        new_width = 518
        new_height = round(height * (new_width / width) / 14) * 14
        image = image.resize((new_width, new_height), Image.Resampling.NEAREST)
        if new_height > 518:
            start_y = (new_height - 518) // 2
            image = image.crop((0, start_y, new_width, start_y + 518))
        mask = np.asarray(image) > 127
        if mask.shape[0] > target_height or mask.shape[1] > target_width:
            raise ValueError(
                f"Mask preprocessing exceeded VGGT tensor shape: {mask.shape} vs "
                f"{(target_height, target_width)}"
            )
        canvas = np.zeros((target_height, target_width), dtype=bool)
        top = (target_height - mask.shape[0]) // 2
        left = (target_width - mask.shape[1]) // 2
        canvas[top : top + mask.shape[0], left : left + mask.shape[1]] = mask
        masks.append(canvas)
    return np.stack(masks)


def run_berry(
    *,
    model: Any,
    torch: Any,
    berry_manifest_path: Path,
    input_root: Path,
    output_root: Path,
    preprocess: Any,
    unproject: Any,
    pose_decode: Any,
    confidence_threshold: float,
    empty_point_fallback_threshold: float | None,
    minimum_point_count_for_fallback: int,
    point_stride: int,
    input_mode: str,
    device: str,
    dtype: Any,
) -> dict[str, Any]:
    manifest = read_json(berry_manifest_path)
    berry_id = str(manifest["physical_berry_id"])
    image_key = "context_image" if input_mode == "context" else "full_image"
    mask_key = "context_mask" if input_mode == "context" else "full_mask"
    image_paths = [str(input_root / view[image_key]) for view in manifest["views"]]
    mask_paths = [str(input_root / view[mask_key]) for view in manifest["views"]]
    images = preprocess(image_paths, mode="crop")
    if device == "mps":
        images = images.to(device=device, dtype=dtype)
    else:
        images = images.to(device)
    masks = preprocess_masks(mask_paths, images.shape[-2], images.shape[-1])

    if device.startswith("cuda"):
        autocast = torch.autocast(device_type="cuda", dtype=dtype)
    else:
        autocast = nullcontext()
    with torch.inference_mode(), autocast:
        if device == "mps":
            # MPS does not provide CUDA-style autocast for this model. Keep the
            # memory-heavy aggregator in bfloat16, then run the retained heads
            # in float32, matching the precision split of the CUDA workflow.
            model_images = images.unsqueeze(0) if images.ndim == 4 else images
            aggregated_tokens, patch_start_idx = model.aggregator(model_images)
            head_tokens = [
                value.float() if value is not None else None
                for value in aggregated_tokens
            ]
            pose_enc_list = model.camera_head(head_tokens)
            depth, depth_conf = model.depth_head(
                head_tokens,
                images=model_images.float(),
                patch_start_idx=patch_start_idx,
            )
            predictions = {
                "pose_enc": pose_enc_list[-1],
                "depth": depth,
                "depth_conf": depth_conf,
            }
            del model_images, aggregated_tokens, head_tokens, pose_enc_list
        else:
            predictions = model(images)
    pose = predictions["pose_enc"]
    extrinsics, intrinsics = pose_decode(pose, images.shape[-2:])
    depths = predictions["depth"][0].detach().float().cpu().numpy()
    confidences = predictions["depth_conf"][0].detach().float().cpu().numpy()
    extrinsics_np = extrinsics[0].detach().float().cpu().numpy()
    intrinsics_np = intrinsics[0].detach().float().cpu().numpy()
    world_points = unproject(depths, extrinsics_np, intrinsics_np)
    colors = (
        images.detach().float().cpu().permute(0, 2, 3, 1).numpy().clip(0.0, 1.0) * 255.0
    ).astype(np.uint8)

    def collect_points(threshold: float):
        all_points: list[np.ndarray] = []
        all_colors: list[np.ndarray] = []
        per_view: list[dict[str, Any]] = []
        for index, view in enumerate(manifest["views"]):
            confidence = confidences[index]
            if confidence.ndim == 3:
                confidence = confidence[..., 0]
            view_points = world_points[index]
            masked_confidence = confidence[masks[index]]
            valid = masks[index] & (confidence >= threshold)
            valid &= np.isfinite(view_points).all(axis=-1)
            if point_stride > 1:
                stride_mask = np.zeros_like(valid)
                stride_mask[::point_stride, ::point_stride] = True
                valid &= stride_mask
            all_points.append(view_points[valid].astype(np.float32))
            all_colors.append(colors[index][valid])
            per_view.append(
                {
                    "view_index": int(view["view_index"]),
                    "frame_index": int(view["frame_index"]),
                    "masked_pixel_count": int(masks[index].sum()),
                    "exported_point_count": int(valid.sum()),
                    "mean_depth_confidence": (
                        float(masked_confidence.mean()) if masked_confidence.size else None
                    ),
                    "median_depth_confidence": (
                        float(np.median(masked_confidence))
                        if masked_confidence.size
                        else None
                    ),
                    "p95_depth_confidence": (
                        float(np.percentile(masked_confidence, 95))
                        if masked_confidence.size
                        else None
                    ),
                    "maximum_depth_confidence": (
                        float(masked_confidence.max())
                        if masked_confidence.size
                        else None
                    ),
                }
            )
        return (
            np.concatenate(all_points, axis=0),
            np.concatenate(all_colors, axis=0),
            per_view,
        )

    applied_confidence_threshold = confidence_threshold
    points, point_colors, per_view = collect_points(applied_confidence_threshold)
    fallback_applied = False
    initial_point_count = int(len(points))
    if (
        initial_point_count < minimum_point_count_for_fallback
        and empty_point_fallback_threshold is not None
    ):
        applied_confidence_threshold = empty_point_fallback_threshold
        points, point_colors, per_view = collect_points(applied_confidence_threshold)
        fallback_applied = True
    if not len(points):
        raise RuntimeError(f"VGGT confidence filtering removed every point for {berry_id}")
    berry_output = output_root / berry_id
    point_cloud_path = berry_output / "object_points.ply"
    export_point_cloud_ply(point_cloud_path, points, point_colors)
    berry_output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        berry_output / "cameras_and_depth_summary.npz",
        extrinsics_camera_from_world=extrinsics_np,
        intrinsics=intrinsics_np,
        frame_indices=np.asarray([view["frame_index"] for view in manifest["views"]]),
        median_masked_depth=np.asarray(
            [np.median(depths[i][..., 0][masks[i]]) for i in range(len(masks))],
            dtype=np.float32,
        ),
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "model": "vggt",
        "mask_method": manifest.get("mask_method"),
        "physical_berry_id": berry_id,
        "source_manifest": str(berry_manifest_path),
        "point_cloud": str(point_cloud_path),
        "coordinate_scale": "uncalibrated_monocular_native_units",
        "depth_confidence_threshold": applied_confidence_threshold,
        "requested_depth_confidence_threshold": confidence_threshold,
        "empty_point_fallback_threshold": empty_point_fallback_threshold,
        "minimum_point_count_for_fallback": minimum_point_count_for_fallback,
        "point_count_before_fallback": initial_point_count,
        "confidence_fallback_applied": fallback_applied,
        "point_stride": point_stride,
        "input_mode": input_mode,
        "inference_dtype": str(dtype).removeprefix("torch."),
        "autocast_enabled": device.startswith("cuda"),
        "explicit_reduced_precision_tensors": device == "mps",
        "mps_execution_strategy": (
            "bfloat16_aggregator_float32_camera_and_depth_heads"
            if device == "mps"
            else None
        ),
        "unused_heads_disabled": device == "mps",
        "sdpa_query_chunk_size": int(
            os.environ.get("VGGT_SDPA_QUERY_CHUNK_SIZE", "0")
        ),
        "view_count": len(manifest["views"]),
        "point_count": int(len(points)),
        "per_view": per_view,
    }
    write_json(berry_output / "reconstruction_report.json", report)
    return report


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for VGGT inference") from exc
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    vggt_repo = Path(args.vggt_repo).resolve()
    VGGT, unproject, preprocess, pose_decode = import_vggt(vggt_repo)
    try:
        vggt_commit = subprocess.check_output(
            ["git", "-C", str(vggt_repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        vggt_commit = None
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    dtype = torch.bfloat16
    if device.startswith("cuda") and torch.cuda.get_device_capability()[0] < 8:
        dtype = torch.float16
    model = VGGT.from_pretrained(args.model_id)
    if device == "mps":
        # Point and tracking predictions are independent heads and are not used
        # by this depth-unprojection pipeline. Avoid allocating them on MPS.
        model.point_head = None
        model.track_head = None
        model.aggregator = model.aggregator.to(device=device, dtype=dtype)
        model.camera_head = model.camera_head.to(device=device, dtype=torch.float32)
        model.depth_head = model.depth_head.to(device=device, dtype=torch.float32)
        model = model.eval()
    else:
        model = model.to(device).eval()
    reports = []
    for manifest_path in sorted((input_root / "berries").glob("*/manifest.json")):
        existing_report_path = (
            output_root / manifest_path.parent.name / "reconstruction_report.json"
        )
        existing_point_cloud = output_root / manifest_path.parent.name / "object_points.ply"
        if existing_report_path.is_file() and existing_point_cloud.is_file():
            report = read_json(existing_report_path)
            if report.get("input_mode") != args.input_mode:
                raise RuntimeError(
                    f"Existing VGGT output uses another input mode: {existing_report_path}"
                )
            applied_threshold = float(report.get("depth_confidence_threshold"))
            allowed_thresholds = {float(args.confidence_threshold)}
            if args.empty_point_fallback_threshold is not None:
                allowed_thresholds.add(float(args.empty_point_fallback_threshold))
            if applied_threshold not in allowed_thresholds:
                raise RuntimeError(
                    "Existing VGGT output uses another confidence threshold: "
                    f"{existing_report_path}"
                )
            reports.append(report)
        else:
            reports.append(
                run_berry(
                    model=model,
                    torch=torch,
                    berry_manifest_path=manifest_path,
                    input_root=input_root,
                    output_root=output_root,
                    preprocess=preprocess,
                    unproject=unproject,
                    pose_decode=pose_decode,
                    confidence_threshold=args.confidence_threshold,
                    empty_point_fallback_threshold=args.empty_point_fallback_threshold,
                    minimum_point_count_for_fallback=(
                        args.minimum_point_count_for_fallback
                    ),
                    point_stride=args.point_stride,
                    input_mode=args.input_mode,
                    device=device,
                    dtype=dtype,
                )
            )
        if device == "mps":
            gc.collect()
            torch.mps.synchronize()
            torch.mps.empty_cache()
    write_json(
        output_root / "run_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": "vggt",
            "model_id": args.model_id,
            "vggt_repo": str(vggt_repo),
            "vggt_commit": vggt_commit,
            "input_mode": args.input_mode,
            "input_root": str(input_root),
            "coordinate_scale": "uncalibrated_monocular_native_units",
            "requested_depth_confidence_threshold": args.confidence_threshold,
            "empty_point_fallback_threshold": args.empty_point_fallback_threshold,
            "minimum_point_count_for_fallback": (
                args.minimum_point_count_for_fallback
            ),
            "sdpa_query_chunk_size": int(
                os.environ.get("VGGT_SDPA_QUERY_CHUNK_SIZE", "0")
            ),
            "reconstructions": reports,
        },
    )
    return reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--vggt-repo", required=True)
    parser.add_argument(
        "--model-id",
        required=True,
        help="Explicit Hugging Face model ID; use VGGT-1B-Commercial for product-compatible trials",
    )
    parser.add_argument("--confidence-threshold", type=float, default=5.0)
    parser.add_argument(
        "--empty-point-fallback-threshold",
        type=float,
        default=None,
        help=(
            "If the requested confidence threshold exports no points for a berry, "
            "retry point filtering at this threshold without rerunning VGGT."
        ),
    )
    parser.add_argument(
        "--minimum-point-count-for-fallback",
        type=int,
        default=1,
        help=(
            "Apply the fallback threshold when the requested threshold exports "
            "fewer than this many points."
        ),
    )
    parser.add_argument("--point-stride", type=int, default=1)
    parser.add_argument(
        "--input-mode",
        choices=("context", "full_frame"),
        default="full_frame",
        help=(
            "Use full_frame for camera-consistent reconstruction. Per-frame context "
            "crops are retained only as an explicit sensitivity trial."
        ),
    )
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    outputs = run(parse_args())
    print(f"VGGT reconstructed {len(outputs)} physical berries")
