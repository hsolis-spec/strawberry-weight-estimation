"""Stage a deterministic-geometry batch from ordered unique dev-set frames."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.prepare_inputs import (
    load_source_config,
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_config = Path(args.source_config).resolve()
    output_root = Path(args.output_root).resolve()
    if args.frame_offset < 0:
        raise ValueError("frame_offset must be nonnegative")
    if args.frame_count <= 0:
        raise ValueError("frame_count must be greater than zero")

    mapping_path, sources = load_source_config(source_config)
    mapping_fields, mapping_rows = read_csv(mapping_path)
    mapped_keys = {
        (row["video_id"], int(row["track_id"])) for row in mapping_rows
    }

    tracks_by_video: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    available_frames: set[tuple[str, int]] = set()
    for source in sources:
        video_id = str(source["video_id"])
        track_fields, track_rows = read_csv(Path(source["tracks_csv"]))
        selected_rows = [
            row
            for row in track_rows
            if (video_id, int(row["track_id"])) in mapped_keys
        ]
        tracks_by_video[video_id] = (track_fields, selected_rows)
        available_frames.update(
            (video_id, int(row["frame_index"])) for row in selected_rows
        )

    ordered_frames = sorted(available_frames)
    batch_frames = ordered_frames[
        args.frame_offset : args.frame_offset + args.frame_count
    ]
    if not batch_frames:
        raise ValueError(
            f"No frames selected at offset {args.frame_offset}; "
            f"only {len(ordered_frames)} unique frames are available"
        )
    batch_frame_set = set(batch_frames)

    output_root.mkdir(parents=True, exist_ok=True)
    staged_mapping = output_root / "mapping.csv"
    write_csv(staged_mapping, mapping_fields, mapping_rows)

    staged_sources: list[dict[str, Any]] = []
    observation_count = 0
    for source in sources:
        video_id = str(source["video_id"])
        track_fields, track_rows = tracks_by_video[video_id]
        batch_rows = [
            row
            for row in track_rows
            if (video_id, int(row["frame_index"])) in batch_frame_set
        ]
        if not batch_rows:
            continue
        staged_tracks = output_root / f"{video_id}_tracks.csv"
        write_csv(staged_tracks, track_fields, batch_rows)
        observation_count += len(batch_rows)
        staged_sources.append(
            {
                "video_id": video_id,
                "video": str(Path(source["video"]).resolve()),
                "tracks_csv": str(staged_tracks),
            }
        )

    staged_config = output_root / "source_config.json"
    staged_config.write_text(
        json.dumps(
            {"mapping_csv": str(staged_mapping), "sources": staged_sources},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    result = {
        "source_config": str(source_config),
        "staged_source_config": str(staged_config),
        "frame_offset": args.frame_offset,
        "requested_frame_count": args.frame_count,
        "selected_unique_frame_count": len(batch_frames),
        "total_available_unique_frame_count": len(ordered_frames),
        "selected_observation_count": observation_count,
        "selected_frames": [
            {"video_id": video_id, "frame_index": frame_index}
            for video_id, frame_index in batch_frames
        ],
    }
    (output_root / "batch_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--frame-offset", type=int, required=True)
    parser.add_argument("--frame-count", type=int, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
