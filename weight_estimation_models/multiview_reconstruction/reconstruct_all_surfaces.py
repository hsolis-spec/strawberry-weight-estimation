"""Run common surface completion for every VGGT or MASt3R-SLAM point cloud."""

from __future__ import annotations

import argparse
from argparse import Namespace
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    utc_now,
    write_csv,
    write_json,
)
from weight_estimation_models.multiview_reconstruction.reconstruct_surface import (  # noqa: E402
    reconstruct,
)


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    point_cloud_root = Path(args.point_cloud_root).resolve()
    output_root = Path(args.output_root).resolve()
    reports: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for point_cloud in sorted(point_cloud_root.glob("*/object_points.ply")):
        berry_id = point_cloud.parent.name
        surface_args = Namespace(
            point_cloud=str(point_cloud),
            output_dir=str(output_root / berry_id),
            model=args.model,
            physical_berry_id=berry_id,
            linear_scale_to_cm=args.linear_scale_to_cm,
            minimum_points=args.minimum_points,
            voxel_size=args.voxel_size,
            outlier_neighbors=args.outlier_neighbors,
            outlier_std_ratio=args.outlier_std_ratio,
            normal_radius=args.normal_radius,
            normal_neighbors=args.normal_neighbors,
            poisson_depth=args.poisson_depth,
            poisson_scale=args.poisson_scale,
        )
        report = reconstruct(surface_args)
        reports.append(report)
        poisson = report["poisson"]
        hull = report["convex_hull_upper_bound"]
        summary.append(
            {
                "model": args.model,
                "physical_berry_id": berry_id,
                "poisson_status": poisson["volume_status"],
                "poisson_watertight": poisson["is_watertight"],
                "poisson_native_volume": poisson["native_volume_units_cubed"],
                "poisson_volume_cm3": poisson["volume_cm3"],
                "convex_hull_native_volume": hull["native_volume_units_cubed"],
                "convex_hull_volume_cm3": hull["volume_cm3"],
                "linear_scale_to_cm": args.linear_scale_to_cm,
                "volume_report": str(output_root / berry_id / "volume_report.json"),
            }
        )
    if not reports:
        raise FileNotFoundError(f"No */object_points.ply files found below {point_cloud_root}")
    write_csv(output_root / "volume_summary.csv", summary)
    write_json(
        output_root / "run_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": args.model,
            "source_point_cloud_root": str(point_cloud_root),
            "linear_scale_to_cm": args.linear_scale_to_cm,
            "reports": reports,
        },
    )
    return reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-cloud-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model", required=True, choices=("vggt", "mast3r_slam"))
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
    outputs = run(parse_args())
    print(f"Reconstructed {len(outputs)} closed-surface candidates")
