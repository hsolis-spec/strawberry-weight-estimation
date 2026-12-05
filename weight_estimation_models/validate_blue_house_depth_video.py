"""Validate one completed Blue House video and write its success checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root.resolve()
    manifest = json.loads((output_root / "run_manifest.json").read_text(encoding="utf-8"))
    observations = read_csv(output_root / "per_observation_slice_estimates.csv")
    selected = read_csv(output_root / "track_estimates_selected_aggregation.csv")

    actual = {
        "observation_count": len(observations),
        "unique_frame_count": len({int(row["frame_index"]) for row in observations}),
        "track_count": len({(row["video_id"], int(row["track_id"])) for row in selected}),
    }
    expected = {
        "observation_count": args.observation_count,
        "unique_frame_count": args.unique_frame_count,
        "track_count": args.track_count,
    }
    if actual != expected:
        raise RuntimeError(f"Output counts {actual} do not match {expected}")
    if manifest["config"]["candidate_id"] != args.candidate_id:
        raise RuntimeError("Candidate ID changed during inference")
    if {row["video_id"] for row in observations} != {args.video_id}:
        raise RuntimeError("Observation output contains an unexpected video_id")
    if len(selected) != args.track_count:
        raise RuntimeError("Selected aggregation did not produce one row per track")

    status_counts: dict[str, int] = {}
    for row in observations:
        status = row["slice_integration_status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    checkpoint = {
        "status": "complete",
        "video_id": args.video_id,
        "candidate_id": args.candidate_id,
        **actual,
        "usable_observation_count": sum(
            status == "ok" for status in (row["slice_integration_status"] for row in observations)
        ),
        "slice_integration_status_counts": status_counts,
        "output_root": str(output_root),
    }
    checkpoint_path = output_root / "VIDEO_SUCCESS.json"
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8"
    )
    return {**checkpoint, "checkpoint": str(checkpoint_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--observation-count", type=int, required=True)
    parser.add_argument("--unique-frame-count", type=int, required=True)
    parser.add_argument("--track-count", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
