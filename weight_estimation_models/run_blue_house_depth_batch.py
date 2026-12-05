"""Run one staged Blue House Depth Pro batch and create a completion checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.run_deterministic_slice_weight_pipeline import (
    read_json,
    run_pipeline,
)


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "weight_estimation_models/depth_pro_vendor/ml-depth-pro/checkpoints/depth_pro.pt"
)


def run(args: argparse.Namespace) -> dict[str, Any]:
    batch_root = args.batch_root.resolve()
    manifest_path = batch_root / "batch_manifest.json"
    completion_path = batch_root / "batch_completion.json"
    if completion_path.exists():
        existing = json.loads(completion_path.read_text(encoding="utf-8"))
        if existing.get("status") == "complete":
            raise RuntimeError(f"Batch is already complete: {batch_root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = read_json(Path(manifest["candidate_config"]))

    run_results: list[dict[str, Any]] = []
    completed_frames: list[dict[str, Any]] = []
    for video in manifest["videos"]:
        run_manifest_path = Path(video["output_root"]) / "run_manifest.json"
        if run_manifest_path.is_file():
            result = read_json(run_manifest_path)
            if result.get("config", {}).get("candidate_id") != config["candidate_id"]:
                raise RuntimeError(
                    f"Existing output uses a different candidate: {run_manifest_path}"
                )
        else:
            pipeline_args = SimpleNamespace(
                video=video["processing_video"],
                tracks_csv=video["tracks_csv"],
                checkpoint=str(args.checkpoint.resolve()),
                output_root=video["output_root"],
                device=args.device,
                track_id=None,
                max_observations=None,
                mask_manifest=None,
                save_depth_maps=False,
            )
            result = run_pipeline(pipeline_args, config)
        if result["unique_frame_count"] != video["selected_unique_frame_count"]:
            raise RuntimeError(
                f"Depth Pro frame-count mismatch for {video['video_id']}: "
                f"{result['unique_frame_count']} != "
                f"{video['selected_unique_frame_count']}"
            )
        run_results.append(
            {
                "video_id": video["video_id"],
                "run_manifest": str(Path(video["output_root"]) / "run_manifest.json"),
                "unique_frame_count": result["unique_frame_count"],
                "output_observation_count": result["output_observation_count"],
                "usable_observation_count": result["usable_observation_count"],
            }
        )
        completed_frames.extend(
            frame
            for frame in manifest["selected_frames"]
            if frame["video_id"] == video["video_id"]
        )
        del result
        gc.collect()
        if args.device == "mps":
            import torch

            torch.mps.empty_cache()

    completion = {
        "status": "complete",
        "batch_index": manifest["batch_index"],
        "candidate_id": config["candidate_id"],
        "completed_unique_frame_count": len(completed_frames),
        "completed_observation_count": sum(
            result["output_observation_count"] for result in run_results
        ),
        "usable_observation_count": sum(
            result["usable_observation_count"] for result in run_results
        ),
        "completed_frames": completed_frames,
        "runs": run_results,
    }
    completion_path.write_text(
        json.dumps(completion, indent=2) + "\n", encoding="utf-8"
    )
    return completion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="cpu")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
