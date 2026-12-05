"""Run patched MASt3R-SLAM and collect strawberry-masked scene geometry."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    read_json,
    utc_now,
    write_json,
)


def point_count(path: Path) -> int | None:
    try:
        from plyfile import PlyData
    except ImportError:
        return None
    return int(PlyData.read(path)["vertex"].count)


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    repo = Path(args.mast3r_slam_repo).resolve()
    config = Path(args.config).resolve()
    main_script = repo / "main.py"
    if not main_script.exists():
        raise FileNotFoundError(f"MASt3R-SLAM main.py not found: {main_script}")
    reports: list[dict[str, Any]] = []

    for manifest_path in sorted((input_root / "berries").glob("*/manifest.json")):
        manifest = read_json(manifest_path)
        berry_id = str(manifest["physical_berry_id"])
        berry_input = manifest_path.parent
        image_dir_name = "context_images" if args.input_mode == "context" else "images"
        mask_dir_name = "context_masks" if args.input_mode == "context" else "masks"
        save_as = f"gflt_{berry_id}"
        command = [
            sys.executable,
            str(main_script),
            "--dataset",
            str(berry_input / image_dir_name),
            "--config",
            str(config),
            "--save-as",
            save_as,
            "--no-viz",
            "--mask-dir",
            str(berry_input / mask_dir_name),
        ]
        subprocess.run(command, cwd=repo, check=True)
        official_output = repo / "logs" / save_as
        masked_source = official_output / f"{image_dir_name}_masked.ply"
        scene_source = official_output / f"{image_dir_name}.ply"
        trajectory_source = official_output / f"{image_dir_name}.txt"
        if not masked_source.exists():
            raise FileNotFoundError(
                f"Patched MASt3R-SLAM did not create {masked_source}. Apply the project patch first."
            )
        berry_output = output_root / berry_id
        berry_output.mkdir(parents=True, exist_ok=True)
        masked_output = berry_output / "object_points.ply"
        shutil.copy2(masked_source, masked_output)
        if args.keep_full_scene and scene_source.exists():
            shutil.copy2(scene_source, berry_output / "full_scene_points.ply")
        if trajectory_source.exists():
            shutil.copy2(trajectory_source, berry_output / "camera_trajectory.txt")
        report = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": "mast3r_slam",
            "physical_berry_id": berry_id,
            "source_manifest": str(manifest_path),
            "point_cloud": str(masked_output),
            "point_count": point_count(masked_output),
            "coordinate_scale": "uncalibrated_monocular_native_units",
            "input_mode": args.input_mode,
            "official_run_directory": str(official_output),
            "config": str(config),
            "input_mode": args.input_mode,
            "command": command,
        }
        write_json(berry_output / "reconstruction_report.json", report)
        reports.append(report)

    write_json(
        output_root / "run_manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "model": "mast3r_slam",
            "input_root": str(input_root),
            "config": str(config),
            "coordinate_scale": "uncalibrated_monocular_native_units",
            "reconstructions": reports,
        },
    )
    return reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--mast3r-slam-repo", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input-mode", choices=("context", "full_frame"), default="context")
    parser.add_argument("--keep-full-scene", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    outputs = run(parse_args())
    print(f"MASt3R-SLAM reconstructed {len(outputs)} physical berries")
