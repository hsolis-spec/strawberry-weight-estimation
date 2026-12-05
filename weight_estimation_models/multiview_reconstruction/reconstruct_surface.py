"""Convert a reconstructed strawberry point cloud into a closed surface mesh.

Poisson surface reconstruction is the primary completion method. A convex hull
is also emitted as an explicit upper-bound diagnostic. Neither result is in
milliliters until a linear scale-to-centimeters calibration is supplied.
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
    write_json,
)


def keep_largest_component(mesh: Any) -> Any:
    triangle_clusters, counts, _ = mesh.cluster_connected_triangles()
    clusters = np.asarray(triangle_clusters)
    counts = np.asarray(counts)
    if not len(counts):
        return mesh
    largest = int(np.argmax(counts))
    mesh.remove_triangles_by_mask(clusters != largest)
    mesh.remove_unreferenced_vertices()
    return mesh


def reconstruct(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import open3d as o3d
    except ImportError as exc:
        raise RuntimeError("Install open3d to reconstruct point-cloud surfaces") from exc
    point_cloud_path = Path(args.point_cloud).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cloud = o3d.io.read_point_cloud(str(point_cloud_path))
    if len(cloud.points) < args.minimum_points:
        raise ValueError(
            f"Only {len(cloud.points)} points in {point_cloud_path}; need {args.minimum_points}"
        )
    if args.voxel_size > 0:
        cloud = cloud.voxel_down_sample(args.voxel_size)
    if args.outlier_neighbors > 0:
        cloud, _ = cloud.remove_statistical_outlier(
            nb_neighbors=args.outlier_neighbors,
            std_ratio=args.outlier_std_ratio,
        )
    normal_radius = args.normal_radius
    if normal_radius <= 0:
        neighbor_distances = np.asarray(cloud.compute_nearest_neighbor_distance())
        finite_distances = neighbor_distances[
            np.isfinite(neighbor_distances) & (neighbor_distances > 0)
        ]
        if not len(finite_distances):
            raise ValueError("Could not estimate a scale-relative normal radius")
        normal_radius = float(np.median(finite_distances) * 4.0)
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius,
            max_nn=args.normal_neighbors,
        )
    )
    cloud.orient_normals_consistent_tangent_plane(args.normal_neighbors)

    poisson, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud,
        depth=args.poisson_depth,
        scale=args.poisson_scale,
        linear_fit=False,
    )
    poisson = keep_largest_component(poisson)
    poisson.compute_vertex_normals()
    poisson_path = output_dir / "poisson_mesh.ply"
    o3d.io.write_triangle_mesh(str(poisson_path), poisson, write_ascii=False)

    hull, _ = cloud.compute_convex_hull()
    hull.compute_vertex_normals()
    hull_path = output_dir / "convex_hull_upper_bound.ply"
    o3d.io.write_triangle_mesh(str(hull_path), hull, write_ascii=False)

    scale = args.linear_scale_to_cm
    poisson_report = mesh_volume_report(
        poisson_path,
        method="poisson_shape_completion",
        model=args.model,
        physical_berry_id=args.physical_berry_id,
        linear_scale_to_cm=scale,
        extra={"role": "primary_candidate"},
    )
    hull_report = mesh_volume_report(
        hull_path,
        method="convex_hull",
        model=args.model,
        physical_berry_id=args.physical_berry_id,
        linear_scale_to_cm=scale,
        extra={"role": "upper_bound_diagnostic"},
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "model": args.model,
        "physical_berry_id": args.physical_berry_id,
        "source_point_cloud": str(point_cloud_path),
        "input_point_count": int(len(cloud.points)),
        "settings": {
            "voxel_size": args.voxel_size,
            "outlier_neighbors": args.outlier_neighbors,
            "outlier_std_ratio": args.outlier_std_ratio,
            "normal_radius": normal_radius,
            "normal_radius_requested": args.normal_radius,
            "normal_neighbors": args.normal_neighbors,
            "poisson_depth": args.poisson_depth,
            "poisson_scale": args.poisson_scale,
        },
        "poisson": poisson_report,
        "convex_hull_upper_bound": hull_report,
    }
    write_json(output_dir / "volume_report.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-cloud", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--physical-berry-id", required=True)
    parser.add_argument("--linear-scale-to-cm", type=float)
    parser.add_argument("--minimum-points", type=int, default=100)
    parser.add_argument("--voxel-size", type=float, default=0.0)
    parser.add_argument("--outlier-neighbors", type=int, default=20)
    parser.add_argument("--outlier-std-ratio", type=float, default=2.0)
    parser.add_argument(
        "--normal-radius",
        type=float,
        default=0.0,
        help="Native-coordinate radius; 0 derives 4x median nearest-neighbor distance",
    )
    parser.add_argument("--normal-neighbors", type=int, default=30)
    parser.add_argument("--poisson-depth", type=int, default=8)
    parser.add_argument("--poisson-scale", type=float, default=1.1)
    return parser.parse_args()


if __name__ == "__main__":
    result = reconstruct(parse_args())
    print(result["poisson"]["volume_status"])
