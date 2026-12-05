"""Stage the next checkpointed Depth Pro batch for Blue House pseudo-labeling."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION_ROOT = PROJECT_ROOT / "reports/blue_house_weight_pseudo_labels_nov20"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def completed_frames(batches_root: Path) -> set[tuple[str, int]]:
    completed: set[tuple[str, int]] = set()
    for completion_path in sorted(batches_root.glob("batch_*/batch_completion.json")):
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        if completion.get("status") != "complete":
            continue
        for frame in completion["completed_frames"]:
            completed.add((str(frame["video_id"]), int(frame["frame_index"])))
    return completed


def run(args: argparse.Namespace) -> dict[str, Any]:
    selection_root = args.selection_root.resolve()
    observations_path = selection_root / "selected_track_observations.csv"
    frames_path = selection_root / "selected_unique_frames.csv"
    candidate_config = selection_root / "frozen_candidate_pipeline_config.json"
    if not observations_path.is_file() or not frames_path.is_file():
        raise FileNotFoundError("Steps 1 and 2 must be completed before batching")
    if not candidate_config.is_file():
        raise FileNotFoundError(f"Missing frozen candidate config: {candidate_config}")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    observation_fields, observations = read_csv(observations_path)
    _, ordered_frame_rows = read_csv(frames_path)
    ordered_frames = [
        (row["video_id"], int(row["frame_index"])) for row in ordered_frame_rows
    ]
    if len(ordered_frames) != len(set(ordered_frames)):
        raise RuntimeError("selected_unique_frames.csv contains duplicate frame keys")

    batches_root = selection_root / "depth_batches"
    done = completed_frames(batches_root)
    pending = [frame for frame in ordered_frames if frame not in done]
    batch_frames = pending[: args.batch_size]
    if not batch_frames:
        raise RuntimeError("No pending selected Depth Pro frames remain")

    existing_indices = []
    for path in batches_root.glob("batch_*"):
        try:
            existing_indices.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    batch_index = max(existing_indices, default=-1) + 1
    batch_root = batches_root / f"batch_{batch_index:03d}"
    inputs_root = batch_root / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=False)

    frame_set = set(batch_frames)
    selected_observations = [
        row
        for row in observations
        if (row["video_id"], int(row["frame_index"])) in frame_set
    ]
    videos: list[dict[str, Any]] = []
    for video_id in sorted({frame[0] for frame in batch_frames}):
        rows = [row for row in selected_observations if row["video_id"] == video_id]
        tracks_path = inputs_root / f"{video_id}_selected_tracks.csv"
        write_csv(tracks_path, observation_fields, rows)
        processing_videos = {row["processing_video"] for row in rows}
        if len(processing_videos) != 1:
            raise RuntimeError(f"Ambiguous processing video for {video_id}")
        videos.append(
            {
                "video_id": video_id,
                "processing_video": processing_videos.pop(),
                "tracks_csv": str(tracks_path),
                "selected_unique_frame_count": len(
                    {int(row["frame_index"]) for row in rows}
                ),
                "selected_observation_count": len(rows),
                "output_root": str(batch_root / "inference" / video_id),
            }
        )

    manifest = {
        "status": "staged_not_run",
        "batch_index": batch_index,
        "requested_frame_count": args.batch_size,
        "selected_unique_frame_count": len(batch_frames),
        "selected_observation_count": len(selected_observations),
        "completed_unique_frame_count_before_batch": len(done),
        "pending_unique_frame_count_before_batch": len(pending),
        "total_selected_unique_frame_count": len(ordered_frames),
        "candidate_config": str(candidate_config),
        "selected_frames": [
            {"video_id": video_id, "frame_index": frame_index}
            for video_id, frame_index in batch_frames
        ],
        "videos": videos,
    }
    (batch_root / "batch_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return {**manifest, "batch_root": str(batch_root)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-root", type=Path, default=DEFAULT_SELECTION_ROOT)
    parser.add_argument("--batch-size", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
