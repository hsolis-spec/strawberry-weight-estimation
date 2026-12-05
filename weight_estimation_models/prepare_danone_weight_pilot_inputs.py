"""Stage the fixed Danone ground-truth pilot for frozen weight labelers.

The source observations come from the original hand-labeled Label Studio
tracks. Detector and tracker predictions are intentionally excluded. Manual
boxes have no detector confidence, so each observation receives the same
neutral confidence of 1.0.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PILOT = (
    PROJECT_ROOT / "reports/danone_weight_pilot_ground_truth_nov22/pilot_sample.csv"
)
DEFAULT_FRAMES = PROJECT_ROOT / "datasets/danone_quality_track_frames_sep16/all_frames.csv"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports/danone_weight_pilot_ground_truth_nov22/model_inputs"
)

TRACK_FIELDS = [
    "video_id",
    "frame_index",
    "track_id",
    "track_label",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "timestamp_seconds",
    "pilot_berry_id",
    "item_id",
    "source_track_id",
    "source_observation_id",
    "annotation_source",
    "confidence_source",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def evenly_spaced(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            int(row["source_frame_index"]),
            row["source_track_id"],
            row["observation_id"],
        ),
    )
    if len(ordered) <= count:
        return ordered
    indices = sorted(
        set(int(round(value)) for value in np.linspace(0, len(ordered) - 1, count))
    )
    if len(indices) != count:
        raise RuntimeError(f"Expected {count} distinct temporal indices, found {len(indices)}")
    return [ordered[index] for index in indices]


def run(args: argparse.Namespace) -> dict[str, Any]:
    pilot_path = Path(args.pilot_csv).resolve()
    frames_path = Path(args.frames_csv).resolve()
    output_root = Path(args.output_root).resolve()
    pilot = read_csv(pilot_path)
    if [row["pilot_berry_id"] for row in pilot] != [f"B{i:02d}" for i in range(1, 11)]:
        raise RuntimeError("Pilot CSV must contain B01 through B10 in chart order")

    wanted_items = {row["item_id"] for row in pilot}
    frames = [
        row
        for row in read_csv(frames_path)
        if row["item_id"] in wanted_items and row["source_family"] == "ground_truth_ripe_track"
    ]
    by_item: dict[str, list[dict[str, str]]] = {}
    for row in frames:
        by_item.setdefault(row["item_id"], []).append(row)
    missing = sorted(wanted_items - set(by_item))
    if missing:
        raise RuntimeError(f"Pilot berries are missing ground-truth frames: {missing}")

    all_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    source_rows: dict[str, dict[str, str]] = {}
    for synthetic_track_id, pilot_row in enumerate(pilot, start=1):
        item_id = pilot_row["item_id"]
        available = by_item[item_id]
        selected = evenly_spaced(available, args.max_observations_per_berry)
        if len(selected) < args.min_vggt_views:
            raise RuntimeError(
                f"{item_id} has only {len(selected)} selected views; "
                f"at least {args.min_vggt_views} are required"
            )
        video_id = pilot_row["video_id"]
        video_path = (PROJECT_ROOT / pilot_row["video_path"]).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        source_rows.setdefault(
            video_id,
            {
                "video_id": video_id,
                "video": os.path.relpath(video_path, output_root),
                "tracks_csv": "selected_ground_truth_tracks.csv",
            },
        )
        mapping_rows.append(
            {
                "physical_berry_id": pilot_row["pilot_berry_id"],
                "video_id": video_id,
                "track_id": synthetic_track_id,
                "track_label": pilot_row["source_track_ids"],
                "source_item_id": item_id,
                "source_track_ids": pilot_row["source_track_ids"],
                "recorded_weight_g": "",
                "recorded_volume_ml": "",
                "selected_observation_count": len(selected),
            }
        )
        selection_rows.append(
            {
                "pilot_berry_id": pilot_row["pilot_berry_id"],
                "item_id": item_id,
                "video_id": video_id,
                "source_track_ids": pilot_row["source_track_ids"],
                "synthetic_track_id": synthetic_track_id,
                "available_observation_count": len(available),
                "selected_observation_count": len(selected),
                "selected_frame_indices": ";".join(
                    row["source_frame_index"] for row in selected
                ),
            }
        )
        for row in available:
            prepared = (
                {
                    "video_id": video_id,
                    "frame_index": int(row["source_frame_index"]),
                    "track_id": synthetic_track_id,
                    "track_label": pilot_row["source_track_ids"],
                    "confidence": 1.0,
                    "x1": float(row["source_x1"]),
                    "y1": float(row["source_y1"]),
                    "x2": float(row["source_x2"]),
                    "y2": float(row["source_y2"]),
                    "timestamp_seconds": float(row["source_time_s"]),
                    "pilot_berry_id": pilot_row["pilot_berry_id"],
                    "item_id": item_id,
                    "source_track_id": row["source_track_id"],
                    "source_observation_id": row["observation_id"],
                    "annotation_source": "clean_july30_label_studio_ground_truth",
                    "confidence_source": "uniform_manual_annotation_no_detector_score",
                }
            )
            all_rows.append(prepared)
            if row in selected:
                selected_rows.append(prepared)

    output_root.mkdir(parents=True, exist_ok=True)
    all_tracks_path = output_root / "all_ground_truth_tracks.csv"
    selected_tracks_path = output_root / "selected_ground_truth_tracks.csv"
    mapping_path = output_root / "mapping.csv"
    selection_path = output_root / "selection_manifest.csv"
    all_config_path = output_root / "source_config_all_views.json"
    selected_config_path = output_root / "source_config_selected_32views.json"
    write_csv(all_tracks_path, all_rows, TRACK_FIELDS)
    write_csv(selected_tracks_path, selected_rows, TRACK_FIELDS)
    write_csv(mapping_path, mapping_rows, list(mapping_rows[0]))
    write_csv(selection_path, selection_rows, list(selection_rows[0]))

    all_by_video_root = output_root / "all_tracks_by_video"
    selected_by_video_root = output_root / "selected_tracks_by_video"
    all_sources: list[dict[str, str]] = []
    selected_sources: list[dict[str, str]] = []
    for video_id, source in source_rows.items():
        all_video_path = all_by_video_root / f"{video_id}.csv"
        selected_video_path = selected_by_video_root / f"{video_id}.csv"
        write_csv(
            all_video_path,
            [row for row in all_rows if row["video_id"] == video_id],
            TRACK_FIELDS,
        )
        write_csv(
            selected_video_path,
            [row for row in selected_rows if row["video_id"] == video_id],
            TRACK_FIELDS,
        )
        all_sources.append(
            {
                "video_id": video_id,
                "video": source["video"],
                "tracks_csv": os.path.relpath(all_video_path, output_root),
            }
        )
        selected_sources.append(
            {
                "video_id": video_id,
                "video": source["video"],
                "tracks_csv": os.path.relpath(selected_video_path, output_root),
            }
        )

    all_config_path.write_text(
        json.dumps(
            {"mapping_csv": mapping_path.name, "sources": all_sources},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    selected_config_path.write_text(
        json.dumps(
            {"mapping_csv": mapping_path.name, "sources": selected_sources},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    frame_keys = {(row["video_id"], int(row["frame_index"])) for row in selected_rows}
    manifest = {
        "status": "prepared_no_inference_run",
        "source_bucket": "danone",
        "annotation_policy": "original_clean_july30_label_studio_ground_truth_only",
        "detector_tracker_outputs_used": False,
        "pilot_berry_count": len(pilot),
        "all_observation_count": len(all_rows),
        "selected_observation_count": len(selected_rows),
        "unique_video_frame_count": len(frame_keys),
        "maximum_observations_per_berry": args.max_observations_per_berry,
        "minimum_vggt_views_required": args.min_vggt_views,
        "confidence_policy": "uniform_1.0_for_manual_boxes",
        "pilot_csv": str(pilot_path),
        "ground_truth_frame_manifest": str(frames_path),
        "all_tracks_csv": str(all_tracks_path),
        "selected_tracks_csv": str(selected_tracks_path),
        "mapping_csv": str(mapping_path),
        "selection_manifest_csv": str(selection_path),
        "all_views_source_config": str(all_config_path),
        "selected_views_source_config": str(selected_config_path),
    }
    (output_root / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-csv", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--frames-csv", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-observations-per-berry", type=int, default=32)
    parser.add_argument("--min-vggt-views", type=int, default=8)
    args = parser.parse_args()
    if args.max_observations_per_berry < args.min_vggt_views:
        parser.error("maximum observations must be at least the VGGT view count")
    return args


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
