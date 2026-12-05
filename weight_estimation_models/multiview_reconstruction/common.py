"""Common manifest, mesh, and reporting helpers for 3D reconstruction."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = "strawberry_3d_reconstruction_v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_trimesh_mesh(path: Path):
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("Install trimesh to inspect reconstructed meshes") from exc

    loaded = trimesh.load(path, force=None, process=False)
    if isinstance(loaded, trimesh.Scene):
        meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No triangle mesh geometry found in {path}")
        return trimesh.util.concatenate(meshes)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"Expected a triangle mesh, got {type(loaded).__name__}: {path}")
    return loaded


def mesh_volume_report(
    mesh_path: Path,
    *,
    method: str,
    model: str,
    physical_berry_id: str,
    linear_scale_to_cm: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure enclosed mesh volume without silently claiming metric scale."""

    mesh = load_trimesh_mesh(mesh_path)
    mesh.remove_unreferenced_vertices()
    watertight = bool(mesh.is_watertight)
    winding_consistent = bool(mesh.is_winding_consistent)
    native_volume = abs(float(mesh.volume)) if watertight else None
    scale = None if linear_scale_to_cm is None else float(linear_scale_to_cm)
    volume_cm3 = None
    if native_volume is not None and scale is not None:
        volume_cm3 = native_volume * scale**3

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "model": model,
        "method": method,
        "physical_berry_id": physical_berry_id,
        "mesh_path": str(mesh_path),
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "is_watertight": watertight,
        "is_winding_consistent": winding_consistent,
        "native_volume_units_cubed": native_volume,
        "linear_scale_to_cm": scale,
        "volume_cm3": volume_cm3,
        "metric_status": "calibrated" if volume_cm3 is not None else "native_scale_only",
        "volume_status": "ok" if native_volume is not None else "invalid_open_mesh",
    }
    if extra:
        report.update(extra)
    return report


def export_point_cloud_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write a point-cloud PLY without loading Open3D beside PyTorch."""

    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("Install trimesh to export reconstruction point clouds") from exc

    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors).reshape(-1, 3)
    if len(points) != len(colors):
        raise ValueError("Point and color counts differ")
    if not len(points):
        raise ValueError("Cannot export an empty point cloud")
    if np.issubdtype(colors.dtype, np.floating):
        if colors.max(initial=0.0) <= 1.0:
            colors = colors * 255.0
        colors = np.rint(colors)
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cloud = trimesh.points.PointCloud(vertices=points, colors=colors)
    cloud.export(path, file_type="ply")
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Trimesh could not write {path}")


def evenly_spaced_indices(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    return sorted(set(int(round(value)) for value in np.linspace(0, length - 1, count)))


def select_track_rows(rows: Iterable[dict[str, Any]], max_views: int) -> list[dict[str, Any]]:
    """Uniformly sample time while guaranteeing at least one view per track fragment."""

    ordered = sorted(rows, key=lambda row: (int(row["frame_index"]), int(row["track_id"])))
    if len(ordered) <= max_views:
        return ordered

    fragment_midpoints: list[dict[str, Any]] = []
    by_track: dict[int, list[dict[str, Any]]] = {}
    for row in ordered:
        by_track.setdefault(int(row["track_id"]), []).append(row)
    if len(by_track) > max_views:
        raise ValueError(
            f"max_views={max_views} cannot cover all {len(by_track)} track fragments"
        )
    for track_rows in by_track.values():
        fragment_midpoints.append(track_rows[len(track_rows) // 2])

    selected_keys = {
        (int(row["frame_index"]), int(row["track_id"])) for row in fragment_midpoints
    }
    slots = max(0, max_views - len(selected_keys))
    remaining = [
        row
        for row in ordered
        if (int(row["frame_index"]), int(row["track_id"])) not in selected_keys
    ]
    for index in evenly_spaced_indices(len(remaining), slots):
        row = remaining[index]
        selected_keys.add((int(row["frame_index"]), int(row["track_id"])))
    selected = [
        row
        for row in ordered
        if (int(row["frame_index"]), int(row["track_id"])) in selected_keys
    ]
    return selected[:max_views]


def repeat_track_rows_to_count(
    rows: Iterable[dict[str, Any]], target_count: int
) -> list[dict[str, Any]]:
    """Repeat ordered observations evenly until an exact view count is reached."""

    ordered = sorted(rows, key=lambda row: (int(row["frame_index"]), int(row["track_id"])))
    if target_count <= 0:
        return []
    if not ordered:
        raise ValueError("Cannot repeat an empty set of track observations")
    if len(ordered) >= target_count:
        return ordered[:target_count]
    indices = np.rint(np.linspace(0, len(ordered) - 1, target_count)).astype(int)
    return [ordered[int(index)] for index in indices]
