"""Stage the next missing Depth Pro batch for the LS001-LS010 32-frame policy."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
from typing import Any

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.analyze_deterministic_frame_convergence import (
    select_track_rows,
)
from weight_estimation_models.multiview_reconstruction.prepare_inputs import (
    load_source_config,
)
from weight_estimation_models.sam2_track_masks import (
    Sam2MaskStore,
    mask_metadata_touches_frame_edge,
)


DEFAULT_SOURCE_CONFIG = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov9/inputs/ls_weight_dev_sources_ls001_ls010.json"
)
DEFAULT_MASK_MANIFEST = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local/direct_sam2_depthpro_ls001_ls014"
    / "sam2_masks/sam2_mask_manifest.csv"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "deterministic_candidates_ls001_ls010_32frames"
)
DEFAULT_LEGACY_GEOMETRY = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "deterministic_candidates_ls001_ls010/batches/batch_000_frames_0000_0019/geometry"
)
FRAMES_PER_BERRY = 32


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


def completed_observations(geometry_roots: list[Path]) -> set[tuple[str, int, int]]:
    red: set[tuple[str, int, int]] = set()
    sam2: set[tuple[str, int, int]] = set()
    for root in geometry_roots:
        red_path = root / "red_contour_per_observation_geometry_variants.csv"
        sam2_path = root / "sam2_per_observation_geometry_variants.csv"
        if not red_path.is_file() or not sam2_path.is_file():
            continue
        for target, path in ((red, red_path), (sam2, sam2_path)):
            _, rows = read_csv(path)
            for row in rows:
                target.add(
                    (row["video_id"], int(row["track_id"]), int(row["frame_index"]))
                )
    return red & sam2


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_config = Path(args.source_config).resolve()
    mask_manifest = Path(args.mask_manifest).resolve()
    output_root = Path(args.output_root).resolve()
    legacy_geometry = Path(args.legacy_geometry).resolve()
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    mapping_path, sources = load_source_config(source_config)
    mapping_fields, mapping_rows = read_csv(mapping_path)
    berry_by_key = {
        (row["video_id"], int(row["track_id"])): row["physical_berry_id"]
        for row in mapping_rows
    }
    if len(set(berry_by_key.values())) != 10:
        raise RuntimeError("Expected mappings for exactly LS001-LS010")

    mask_store = Sam2MaskStore(mask_manifest)
    source_by_video = {str(source["video_id"]): source for source in sources}
    track_fields_by_video: dict[str, list[str]] = {}
    track_rows_by_key: dict[tuple[str, int, int], dict[str, str]] = {}
    eligible_by_berry: dict[str, list[dict[str, str]]] = defaultdict(list)

    for video_id, source in source_by_video.items():
        capture = cv2.VideoCapture(str(Path(source["video"])))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {source['video']}")
        frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        fields, rows = read_csv(Path(source["tracks_csv"]))
        track_fields_by_video[video_id] = fields
        for row in rows:
            key = (video_id, int(row["track_id"]))
            berry_id = berry_by_key.get(key)
            if berry_id is None:
                continue
            observation_key = (video_id, int(row["track_id"]), int(row["frame_index"]))
            observation = mask_store.observation(*observation_key)
            if observation.mask_status != "ok":
                continue
            if mask_metadata_touches_frame_edge(
                observation.metadata, frame_width, frame_height, 0
            ):
                continue
            staged = dict(row)
            staged["physical_berry_id"] = berry_id
            track_rows_by_key[observation_key] = row
            eligible_by_berry[berry_id].append(staged)

    selected_keys: set[tuple[str, int, int]] = set()
    selection_rows: list[dict[str, Any]] = []
    for berry_id in sorted(eligible_by_berry):
        selected = select_track_rows(eligible_by_berry[berry_id], FRAMES_PER_BERRY)
        if len(selected) != FRAMES_PER_BERRY:
            raise RuntimeError(
                f"Expected {FRAMES_PER_BERRY} selected observations for {berry_id}, "
                f"found {len(selected)}"
            )
        for row in selected:
            key = (row["video_id"], int(row["track_id"]), int(row["frame_index"]))
            selected_keys.add(key)
            selection_rows.append(
                {
                    "physical_berry_id": berry_id,
                    "video_id": key[0],
                    "track_id": key[1],
                    "frame_index": key[2],
                }
            )
    if len(selected_keys) != 320:
        raise RuntimeError(f"Expected 320 selected observations, found {len(selected_keys)}")

    prior_geometry_roots = [legacy_geometry]
    prior_geometry_roots.extend(sorted((output_root / "batches").glob("*/geometry")))
    completed = completed_observations(prior_geometry_roots)
    completed_selected = selected_keys & completed

    selected_by_frame: dict[tuple[str, int], set[tuple[str, int, int]]] = defaultdict(set)
    for key in selected_keys:
        selected_by_frame[(key[0], key[2])].add(key)
    pending_frames = sorted(
        frame_key
        for frame_key, observation_keys in selected_by_frame.items()
        if not observation_keys.issubset(completed_selected)
    )
    batch_frames = pending_frames[: args.batch_size]
    if not batch_frames:
        raise RuntimeError("No pending 32-frame-policy Depth Pro frames remain")
    batch_frame_set = set(batch_frames)
    batch_keys = sorted(
        key for key in selected_keys if (key[0], key[2]) in batch_frame_set
    )

    batches_root = output_root / "batches"
    existing_indices = []
    for path in batches_root.glob("batch_*"):
        try:
            existing_indices.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    batch_index = max(existing_indices, default=-1) + 1
    batch_root = batches_root / f"batch_{batch_index:03d}_new_depth_frames"
    if batch_root.exists():
        raise RuntimeError(f"Batch output already exists: {batch_root}")
    inputs_root = batch_root / "inputs"
    inputs_root.mkdir(parents=True, exist_ok=False)

    staged_mapping = inputs_root / "mapping.csv"
    write_csv(staged_mapping, mapping_fields, mapping_rows)
    staged_sources: list[dict[str, Any]] = []
    for video_id, source in source_by_video.items():
        rows = [
            track_rows_by_key[key]
            for key in batch_keys
            if key[0] == video_id
        ]
        if not rows:
            continue
        staged_tracks = inputs_root / f"{video_id}_tracks.csv"
        write_csv(staged_tracks, track_fields_by_video[video_id], rows)
        staged_sources.append(
            {
                "video_id": video_id,
                "video": str(Path(source["video"]).resolve()),
                "tracks_csv": str(staged_tracks),
            }
        )

    staged_config = inputs_root / "source_config.json"
    staged_config.write_text(
        json.dumps(
            {"mapping_csv": str(staged_mapping), "sources": staged_sources}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    write_csv(
        output_root / "selection_manifest.csv",
        ["physical_berry_id", "video_id", "track_id", "frame_index"],
        sorted(
            selection_rows,
            key=lambda row: (
                row["physical_berry_id"],
                row["frame_index"],
                row["track_id"],
            ),
        ),
    )
    result = {
        "policy": "32 shared SAM2-eligible temporally uniform frames per berry",
        "selected_observation_count": len(selected_keys),
        "selected_unique_frame_count": len(selected_by_frame),
        "completed_selected_observation_count_before_batch": len(completed_selected),
        "pending_unique_frame_count_before_batch": len(pending_frames),
        "batch_index": batch_index,
        "batch_unique_frame_count": len(batch_frames),
        "batch_observation_count": len(batch_keys),
        "batch_frames": [
            {"video_id": video_id, "frame_index": frame_index}
            for video_id, frame_index in batch_frames
        ],
        "batch_root": str(batch_root),
        "staged_source_config": str(staged_config),
    }
    (batch_root / "batch_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "selection_summary.json").write_text(
        json.dumps(
            {
                "policy": result["policy"],
                "selected_observation_count": len(selected_keys),
                "selected_unique_frame_count": len(selected_by_frame),
                "legacy_completed_selected_observation_count": len(
                    selected_keys & completed_observations([legacy_geometry])
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, default=DEFAULT_SOURCE_CONFIG)
    parser.add_argument("--mask-manifest", type=Path, default=DEFAULT_MASK_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--legacy-geometry", type=Path, default=DEFAULT_LEGACY_GEOMETRY)
    parser.add_argument("--batch-size", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
