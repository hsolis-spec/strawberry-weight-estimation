"""Checkpoint complete SAM2 track-mask folders after an interrupted run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.generate_sam2_track_masks import (
    REQUIRED_TRACKS,
    box_diagnostics,
    expand_box,
    load_sources,
    read_csv,
    select_prompt,
    track_checkpoint_path,
    write_progress_tables,
    write_track_checkpoint,
)
from weight_estimation_models.sam2_track_masks import (
    SAM2_MASK_METHOD,
    SAM2_MASK_SCHEMA_VERSION,
)


def video_dimensions(path: Path) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.release()
    return width, height


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_config = Path(args.source_config).resolve()
    output_root = Path(args.output_root).resolve()
    mapping, sources = load_sources(source_config)
    requested = {(row["video_id"], int(row["track_id"])) for row in mapping}
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []

    for source in sources:
        video_id = str(source["video_id"])
        wanted = {track_id for source_id, track_id in requested if source_id == video_id}
        tracks = read_csv(Path(source["tracks_csv"]), REQUIRED_TRACKS)
        by_track: dict[int, list[dict[str, str]]] = {}
        for row in tracks:
            track_id = int(row["track_id"])
            if track_id in wanted:
                by_track.setdefault(track_id, []).append(row)
        width, height = video_dimensions(Path(source["video"]))

        for track_id, rows in sorted(by_track.items()):
            rows.sort(key=lambda row: int(row["frame_index"]))
            prompt = select_prompt(rows)
            prompt_box = expand_box(
                prompt,
                width,
                height,
                args.box_expansion_fraction,
            )
            reconstructed: list[dict[str, Any]] = []
            missing: list[int] = []
            for row in rows:
                frame_index = int(row["frame_index"])
                relative = (
                    Path("masks")
                    / video_id
                    / f"track_{track_id}"
                    / f"frame_{frame_index:06d}.png"
                )
                mask_path = output_root / relative
                if not mask_path.is_file():
                    missing.append(frame_index)
                    continue
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    missing.append(frame_index)
                    continue
                reconstructed.append(
                    {
                        "schema_version": SAM2_MASK_SCHEMA_VERSION,
                        "mask_method": SAM2_MASK_METHOD,
                        "video_id": video_id,
                        "track_id": track_id,
                        "frame_index": frame_index,
                        "detector_confidence": float(row["confidence"]),
                        "detector_x1": float(row["x1"]),
                        "detector_y1": float(row["y1"]),
                        "detector_x2": float(row["x2"]),
                        "detector_y2": float(row["y2"]),
                        "prompt_frame_index": int(prompt["frame_index"]),
                        "prompt_detector_confidence": float(prompt["confidence"]),
                        "prompt_box_x1": float(prompt_box[0]),
                        "prompt_box_y1": float(prompt_box[1]),
                        "prompt_box_x2": float(prompt_box[2]),
                        "prompt_box_y2": float(prompt_box[3]),
                        "mask_status": "ok",
                        "mask_path": str(relative),
                        **box_diagnostics(mask, row),
                    }
                )

            if missing:
                incomplete.append(
                    {
                        "video_id": video_id,
                        "track_id": track_id,
                        "saved_mask_count": len(rows) - len(missing),
                        "expected_mask_count": len(rows),
                        "missing_mask_count": len(missing),
                    }
                )
                continue

            summary = {
                "video_id": video_id,
                "track_id": track_id,
                "first_frame_index": min(int(row["frame_index"]) for row in rows),
                "last_frame_index": max(int(row["frame_index"]) for row in rows),
                "expected_observation_count": len(rows),
                "usable_mask_count": len(reconstructed),
                "prompt_frame_index": int(prompt["frame_index"]),
                "prompt_detector_confidence": float(prompt["confidence"]),
            }
            write_track_checkpoint(
                output_root,
                video_id,
                track_id,
                reconstructed,
                summary,
            )
            all_rows.extend(reconstructed)
            summaries.append(summary)
            completed.append(
                {
                    "video_id": video_id,
                    "track_id": track_id,
                    "checkpoint": str(
                        track_checkpoint_path(output_root, video_id, track_id)
                    ),
                    "mask_count": len(reconstructed),
                }
            )

    write_progress_tables(output_root, all_rows, summaries)
    result = {
        "status": "partial_run_checkpointed",
        "completed_track_count": len(completed),
        "completed_mask_count": len(all_rows),
        "completed_tracks": completed,
        "incomplete_tracks": incomplete,
    }
    (output_root / "checkpoint_summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--box-expansion-fraction", type=float, default=0.15)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
