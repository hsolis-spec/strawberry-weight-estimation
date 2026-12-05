"""Run SAM 3D Objects independently on each prepared strawberry view.

SAM 3D Objects is a single-image completion model, not a multi-view fusion
system. This adapter therefore preserves one mesh per view and reports the
cross-view spread of valid enclosed volumes. It does not average geometry or
claim that a collection of single-view meshes is a fused reconstruction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    mesh_volume_report,
    read_json,
    utc_now,
    write_json,
)


def load_inference(sam_repo: Path, checkpoint_config: Path):
    notebook_dir = sam_repo / "notebook"
    if str(notebook_dir) not in sys.path:
        sys.path.insert(0, str(notebook_dir))
    try:
        from inference import Inference
    except ImportError as exc:
        raise RuntimeError(
            f"Could not import SAM 3D Objects from {sam_repo}. Use its official environment."
        ) from exc
    return Inference(str(checkpoint_config), compile=False)


def as_trimesh(value: Any):
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("Install trimesh in the SAM 3D Objects environment") from exc
    if isinstance(value, trimesh.Trimesh):
        return value
    if isinstance(value, trimesh.Scene):
        meshes = [geometry for geometry in value.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("SAM 3D Objects returned a scene without triangle meshes")
        return trimesh.util.concatenate(meshes)
    raise TypeError(f"SAM 3D Objects returned unsupported mesh type: {type(value).__name__}")


def numeric_list(value: Any) -> list[float] | None:
    """Convert model tensors/arrays to a JSON-safe flat list."""

    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if not len(array) or not np.all(np.isfinite(array)):
        return None
    return [float(item) for item in array]


def scale_xyz(value: Any) -> list[float] | None:
    values = numeric_list(value)
    if values is None:
        return None
    if len(values) == 1:
        return values * 3
    if len(values) < 3:
        return None
    return values[-3:]


def scale_adjusted_volume(
    native_volume: float | None, scale: list[float] | None
) -> float | None:
    if native_volume is None or scale is None:
        return None
    determinant = abs(float(np.prod(np.asarray(scale, dtype=np.float64))))
    if not np.isfinite(determinant) or determinant <= 0:
        return None
    return float(native_volume) * determinant


def summarize_values(values: list[float], trim_fraction: float = 0.2) -> dict[str, Any]:
    finite = np.asarray(
        [float(value) for value in values if np.isfinite(float(value))],
        dtype=np.float64,
    )
    output: dict[str, Any] = {
        "count": int(len(finite)),
        "mean": None,
        "median": None,
        "trimmed_mean_20pct": None,
        "std": None,
        "coefficient_of_variation": None,
    }
    if not len(finite):
        return output
    ordered = np.sort(finite)
    trim = int(np.floor(len(ordered) * trim_fraction))
    trimmed = ordered[trim : len(ordered) - trim] if trim else ordered
    mean = float(np.mean(finite))
    output.update(
        {
            "mean": mean,
            "median": float(np.median(finite)),
            "trimmed_mean_20pct": float(np.mean(trimmed)),
            "std": float(np.std(finite)),
            "coefficient_of_variation": (
                float(np.std(finite) / mean) if mean else None
            ),
        }
    )
    return output


def summarize_view_volumes(reports: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "native_volume_units_cubed",
        "layout_scaled_native_volume_units_cubed",
        "convex_hull_native_volume_units_cubed",
        "convex_hull_layout_scaled_native_volume_units_cubed",
    )
    summaries = {
        field: summarize_values(
            [
                float(report[field])
                for report in reports
                if report.get(field) is not None
            ]
        )
        for field in fields
    }
    native = summaries["native_volume_units_cubed"]
    output: dict[str, Any] = {
        "view_count": len(reports),
        "valid_watertight_view_count": native["count"],
        "volume_summaries": summaries,
    }
    # Retain the original summary keys for compatibility with older reports.
    output.update(
        {
            "native_volume_mean": native["mean"],
            "native_volume_median": native["median"],
            "native_volume_std": native["std"],
            "native_volume_coefficient_of_variation": native[
                "coefficient_of_variation"
            ],
        }
    )
    return output


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    sam_repo = Path(args.sam3d_repo).resolve()
    checkpoint_config = Path(args.checkpoint_config).resolve()
    inference = load_inference(sam_repo, checkpoint_config)
    all_reports: list[dict[str, Any]] = []

    input_keys = {
        "full_frame": ("full_image", "full_mask"),
        "crop": ("crop_image", "crop_mask"),
        "context": ("context_image", "context_mask"),
    }
    image_key, mask_key = input_keys[args.input_mode]
    manifest_paths = sorted((input_root / "berries").glob("*/manifest.json"))
    if args.berry_id:
        manifest_paths = [
            path for path in manifest_paths if path.parent.name == args.berry_id
        ]
        if not manifest_paths:
            raise ValueError(f"No prepared manifest found for {args.berry_id}")
    for manifest_path in manifest_paths:
        manifest = read_json(manifest_path)
        berry_id = str(manifest["physical_berry_id"])
        berry_output = output_root / berry_id
        view_reports: list[dict[str, Any]] = []
        views = list(manifest["views"])
        if args.view_limit is not None:
            views = views[: args.view_limit]
        for view in views:
            view_index = int(view["view_index"])
            image_path = input_root / view[image_key]
            mask_path = input_root / view[mask_key]
            image = np.asarray(Image.open(image_path).convert("RGB"))
            mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
            output = inference(image, mask, seed=args.seed)
            glb = output.get("glb")
            if glb is None:
                raise RuntimeError(
                    "SAM 3D Objects did not return output['glb']; ensure mesh decoding is enabled"
                )
            mesh = as_trimesh(glb).copy()
            mesh.remove_unreferenced_vertices()
            mesh.process(validate=True)
            view_dir = berry_output / f"view_{view_index:03d}"
            view_dir.mkdir(parents=True, exist_ok=True)
            glb_path = view_dir / "sam3d_mesh.glb"
            ply_path = view_dir / "sam3d_mesh.ply"
            mesh.export(glb_path)
            mesh.export(ply_path)
            hull = mesh.convex_hull
            hull_path = view_dir / "sam3d_convex_hull.ply"
            hull.export(hull_path)
            layout_scale = scale_xyz(output.get("scale"))
            report = mesh_volume_report(
                ply_path,
                method="sam3d_objects_single_view_completion",
                model="sam3d_objects",
                physical_berry_id=berry_id,
                linear_scale_to_cm=args.linear_scale_to_cm,
                extra={
                    "view_index": view_index,
                    "frame_index": int(view["frame_index"]),
                    "input_mode": args.input_mode,
                    "seed": args.seed,
                    "source_image": str(image_path),
                    "source_mask": str(mask_path),
                    "glb_path": str(glb_path),
                    "layout_scale_xyz": layout_scale,
                    "layout_rotation": numeric_list(output.get("rotation")),
                    "layout_translation": numeric_list(output.get("translation")),
                },
            )
            hull_report = mesh_volume_report(
                hull_path,
                method="sam3d_objects_single_view_convex_hull",
                model="sam3d_objects",
                physical_berry_id=berry_id,
                linear_scale_to_cm=args.linear_scale_to_cm,
            )
            report["layout_scaled_native_volume_units_cubed"] = scale_adjusted_volume(
                report.get("native_volume_units_cubed"), layout_scale
            )
            report["convex_hull_mesh_path"] = str(hull_path)
            report["convex_hull_native_volume_units_cubed"] = hull_report.get(
                "native_volume_units_cubed"
            )
            report[
                "convex_hull_layout_scaled_native_volume_units_cubed"
            ] = scale_adjusted_volume(
                hull_report.get("native_volume_units_cubed"), layout_scale
            )
            write_json(view_dir / "volume_report.json", report)
            view_reports.append(report)

        berry_report = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": "sam3d_objects",
            "physical_berry_id": berry_id,
            "coordinate_scale": "uncalibrated_single_view_native_units"
            if args.linear_scale_to_cm is None
            else "calibrated_global_linear_scale",
            "interpretation": "independent single-view reconstructions; no multi-view geometry fusion",
            "input_mode": args.input_mode,
            "seed": args.seed,
            "aggregation": summarize_view_volumes(view_reports),
            "views": view_reports,
        }
        write_json(berry_output / "reconstruction_report.json", berry_report)
        all_reports.append(berry_report)

    write_json(
        output_root / args.run_manifest_name,
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": "sam3d_objects",
            "checkpoint_config": str(checkpoint_config),
            "input_root": str(input_root),
            "input_mode": args.input_mode,
            "reconstructions": all_reports,
        },
    )
    return all_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--sam3d-repo", required=True)
    parser.add_argument("--checkpoint-config", required=True)
    parser.add_argument(
        "--input-mode",
        choices=("full_frame", "crop", "context"),
        default="context",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--view-limit", type=int)
    parser.add_argument("--linear-scale-to-cm", type=float)
    parser.add_argument("--berry-id")
    parser.add_argument("--run-manifest-name", default="run_manifest.json")
    return parser.parse_args()


if __name__ == "__main__":
    outputs = run(parse_args())
    print(f"SAM 3D Objects reconstructed {len(outputs)} physical berries")
