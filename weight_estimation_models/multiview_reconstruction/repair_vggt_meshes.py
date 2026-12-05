"""Repair existing VGGT Poisson meshes without rerunning VGGT inference.

The repair methods are deterministic. The direct method performs conservative
triangle cleanup and small-hole filling. The voxel methods remesh the cleaned
surface at fixed resolutions to produce closed volume candidates. All volumes
remain in VGGT native units until a separate all-berry calibration is fitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    mesh_volume_report,
    utc_now,
    write_csv,
    write_json,
)


def clean_mesh(mesh: Any) -> Any:
    import trimesh

    cleaned = mesh.copy()
    cleaned.remove_unreferenced_vertices()
    cleaned.process(validate=True)
    trimesh.repair.fix_normals(cleaned, multibody=True)
    trimesh.repair.fill_holes(cleaned)
    cleaned.remove_unreferenced_vertices()
    return cleaned


def voxel_repair(mesh: Any, resolution: int) -> tuple[Any, str]:
    maximum_extent = float(np.max(np.asarray(mesh.extents, dtype=np.float64)))
    if not np.isfinite(maximum_extent) or maximum_extent <= 0:
        raise ValueError("Mesh has an invalid bounding-box extent")
    pitch = maximum_extent / float(resolution)
    voxels = mesh.voxelized(pitch=pitch)
    voxels.fill()
    repaired = voxels.marching_cubes
    repaired.apply_transform(voxels.transform)
    repaired.process(validate=True)
    repaired.remove_unreferenced_vertices()
    component_policy = "complete_voxel_mesh"
    if not repaired.is_watertight:
        watertight_components = repaired.split(only_watertight=True)
        if watertight_components:
            repaired = max(
                watertight_components,
                key=lambda component: abs(float(component.volume)),
            )
            repaired.process(validate=True)
            repaired.remove_unreferenced_vertices()
            component_policy = "largest_watertight_component"
    return repaired, component_policy


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    try:
        import trimesh
        import skimage  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Install trimesh and scikit-image in the VGGT environment"
        ) from exc

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    resolutions = sorted(set(args.voxel_resolutions))
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    mesh_paths = sorted(input_root.glob("*/poisson_mesh.ply"))
    if not mesh_paths:
        raise FileNotFoundError(f"No */poisson_mesh.ply files found below {input_root}")

    for mesh_path in mesh_paths:
        berry_id = mesh_path.parent.name
        berry_output = output_root / berry_id
        berry_output.mkdir(parents=True, exist_ok=True)
        loaded = trimesh.load(mesh_path, force="mesh", process=False)
        cleaned = clean_mesh(loaded)
        row: dict[str, Any] = {
            "model": "vggt",
            "physical_berry_id": berry_id,
            "source_poisson_mesh": str(mesh_path),
            "source_vertex_count": int(len(loaded.vertices)),
            "source_face_count": int(len(loaded.faces)),
            "source_watertight": bool(loaded.is_watertight),
        }

        direct_path = berry_output / "trimesh_repaired.ply"
        cleaned.export(direct_path)
        direct_report = mesh_volume_report(
            direct_path,
            method="trimesh_cleanup_and_small_hole_fill",
            model="vggt",
            physical_berry_id=berry_id,
        )
        write_json(berry_output / "trimesh_repaired_report.json", direct_report)
        row["trimesh_repair_status"] = direct_report["volume_status"]
        row["trimesh_repair_native_volume"] = direct_report[
            "native_volume_units_cubed"
        ]

        for resolution in resolutions:
            prefix = f"voxel_{resolution:03d}"
            try:
                repaired, component_policy = voxel_repair(cleaned, resolution)
                repaired_path = berry_output / f"{prefix}_repaired.ply"
                repaired.export(repaired_path)
                report = mesh_volume_report(
                    repaired_path,
                    method=(
                        f"voxel_marching_cubes_resolution_{resolution}_"
                        f"{component_policy}"
                    ),
                    model="vggt",
                    physical_berry_id=berry_id,
                )
                write_json(berry_output / f"{prefix}_report.json", report)
                row[f"{prefix}_component_policy"] = component_policy
                row[f"{prefix}_status"] = report["volume_status"]
                row[f"{prefix}_native_volume"] = report[
                    "native_volume_units_cubed"
                ]
            except Exception as exc:  # Preserve other berries and report failure.
                row[f"{prefix}_component_policy"] = "failed"
                row[f"{prefix}_status"] = f"failed:{type(exc).__name__}"
                row[f"{prefix}_native_volume"] = None
                failures.append(
                    {
                        "physical_berry_id": berry_id,
                        "method": prefix,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        rows.append(row)

    write_csv(output_root / "repair_volume_summary.csv", rows)
    write_csv(output_root / "repair_failures.csv", failures)
    write_json(
        output_root / "run_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": "vggt",
            "source_surface_root": str(input_root),
            "repair_methods": ["trimesh_repair"]
            + [f"voxel_{value:03d}" for value in resolutions],
            "random_sampling_used": False,
            "berry_count": len(rows),
            "failure_count": len(failures),
        },
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--voxel-resolutions", type=int, nargs="+", default=[96, 128, 160]
    )
    return parser.parse_args()


if __name__ == "__main__":
    outputs = run(parse_args())
    print(f"Repaired VGGT meshes for {len(outputs)} physical berries")
