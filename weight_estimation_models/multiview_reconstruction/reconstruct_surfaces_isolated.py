"""Reconstruct point-cloud surfaces in isolated per-berry processes.

Open3D's Poisson backend can terminate its host process on certain malformed
point configurations. Running one berry per subprocess keeps those failures
local while preserving the exact reconstruction settings used by
``reconstruct_surface.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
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


def berry_sort_key(path: Path) -> tuple[str, int | str]:
    berry_id = path.parent.name
    prefix = berry_id.rstrip("0123456789")
    suffix = berry_id[len(prefix) :]
    return prefix, int(suffix) if suffix else berry_id


def summary_row(report: dict[str, Any], report_path: Path) -> dict[str, Any]:
    poisson = report["poisson"]
    hull = report["convex_hull_upper_bound"]
    return {
        "model": report["model"],
        "physical_berry_id": report["physical_berry_id"],
        "poisson_status": poisson["volume_status"],
        "poisson_watertight": poisson["is_watertight"],
        "poisson_native_volume": poisson["native_volume_units_cubed"],
        "poisson_volume_cm3": poisson["volume_cm3"],
        "convex_hull_native_volume": hull["native_volume_units_cubed"],
        "convex_hull_volume_cm3": hull["volume_cm3"],
        "volume_report": str(report_path),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_root = Path(args.point_cloud_root).resolve()
    output_root = Path(args.output_root).resolve()
    point_clouds = sorted(input_root.glob("*/object_points.ply"), key=berry_sort_key)
    if not point_clouds:
        raise FileNotFoundError(f"No */object_points.ply files found below {input_root}")

    surface_script = Path(__file__).with_name("reconstruct_surface.py")
    successes: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    reused_count = 0

    for index, point_cloud in enumerate(point_clouds, start=1):
        berry_id = point_cloud.parent.name
        berry_output = output_root / berry_id
        report_path = berry_output / "volume_report.json"
        poisson_path = berry_output / "poisson_mesh.ply"
        if args.resume and report_path.is_file() and poisson_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            successes.append(summary_row(report, report_path))
            reused_count += 1
            print(f"[{index}/{len(point_clouds)}] {berry_id}: reused", flush=True)
            continue

        command = [
            sys.executable,
            str(surface_script),
            "--point-cloud",
            str(point_cloud),
            "--output-dir",
            str(berry_output),
            "--model",
            args.model,
            "--physical-berry-id",
            berry_id,
            "--minimum-points",
            str(args.minimum_points),
            "--voxel-size",
            str(args.voxel_size),
            "--outlier-neighbors",
            str(args.outlier_neighbors),
            "--outlier-std-ratio",
            str(args.outlier_std_ratio),
            "--normal-radius",
            str(args.normal_radius),
            "--normal-neighbors",
            str(args.normal_neighbors),
            "--poisson-depth",
            str(args.poisson_depth),
            "--poisson-scale",
            str(args.poisson_scale),
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode == 0 and report_path.is_file() and poisson_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            successes.append(summary_row(report, report_path))
            print(f"[{index}/{len(point_clouds)}] {berry_id}: complete", flush=True)
            continue

        failures.append(
            {
                "physical_berry_id": berry_id,
                "source_point_cloud": str(point_cloud),
                "return_code": completed.returncode,
                "stdout": completed.stdout.strip(),
                "stderr": completed.stderr.strip(),
            }
        )
        print(f"[{index}/{len(point_clouds)}] {berry_id}: failed", flush=True)

    write_csv(output_root / "volume_summary.csv", successes)
    write_csv(output_root / "surface_failures.csv", failures)
    result = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "model": args.model,
        "source_point_cloud_root": str(input_root),
        "berry_count": len(point_clouds),
        "success_count": len(successes),
        "failure_count": len(failures),
        "reused_count": reused_count,
        "minimum_points": args.minimum_points,
        "settings": {
            "voxel_size": args.voxel_size,
            "outlier_neighbors": args.outlier_neighbors,
            "outlier_std_ratio": args.outlier_std_ratio,
            "normal_radius": args.normal_radius,
            "normal_neighbors": args.normal_neighbors,
            "poisson_depth": args.poisson_depth,
            "poisson_scale": args.poisson_scale,
        },
    }
    write_json(output_root / "run_manifest.json", result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point-cloud-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--minimum-points", type=int, default=100)
    parser.add_argument("--voxel-size", type=float, default=0.0)
    parser.add_argument("--outlier-neighbors", type=int, default=20)
    parser.add_argument("--outlier-std-ratio", type=float, default=2.0)
    parser.add_argument("--normal-radius", type=float, default=0.0)
    parser.add_argument("--normal-neighbors", type=int, default=30)
    parser.add_argument("--poisson-depth", type=int, default=8)
    parser.add_argument("--poisson-scale", type=float, default=1.1)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
