"""Stage all Danone ground-truth strawberry tracks for SAM2 and VGGT.

The clean quality-frame manifest already groups the 123 Label Studio track
fragments into 120 physical strawberries. This script preserves the synthetic
track IDs used by the completed ten-berry pilot, assigns stable IDs to the
remaining fragments, and copies the pilot SAM2 checkpoints into the canonical
full-corpus output so completed inference is not repeated.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FRAMES = PROJECT_ROOT / "datasets/danone_quality_track_frames_sep16/all_frames.csv"
DEFAULT_PILOT_MAPPING = (
    PROJECT_ROOT
    / "reports/danone_weight_pilot_ground_truth_nov22/model_inputs/mapping.csv"
)
DEFAULT_PILOT_SAM2 = (
    PROJECT_ROOT
    / "reports/danone_weight_pilot_ground_truth_nov22/local_step2_sam2_masks"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports/danone_weight_full_corpus_nov24"

EXPECTED_PHYSICAL_BERRIES = 120
EXPECTED_TRACK_FRAGMENTS = 123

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
    "physical_berry_id",
    "source_item_id",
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


def numeric_label(label: str) -> int:
    match = re.search(r"(\d+)$", label)
    if not match:
        raise ValueError(f"Expected a numeric track suffix: {label!r}")
    return int(match.group(1))


def copy_pilot_checkpoints(
    pilot_root: Path,
    output_root: Path,
) -> tuple[int, int]:
    checkpoint_source = pilot_root / "checkpoints"
    mask_source = pilot_root / "masks"
    if not checkpoint_source.is_dir() or not mask_source.is_dir():
        raise FileNotFoundError(f"Incomplete pilot SAM2 output: {pilot_root}")

    checkpoint_target = output_root / "checkpoints"
    mask_target = output_root / "masks"
    shutil.copytree(checkpoint_source, checkpoint_target, dirs_exist_ok=True)
    shutil.copytree(mask_source, mask_target, dirs_exist_ok=True)
    return (
        len(list(checkpoint_target.rglob("track_*.json"))),
        len(list(mask_target.rglob("frame_*.png"))),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    frames_path = Path(args.frames_csv).resolve()
    pilot_mapping_path = Path(args.pilot_mapping_csv).resolve()
    pilot_sam2_root = Path(args.pilot_sam2_root).resolve()
    report_root = Path(args.output_root).resolve()
    input_root = report_root / "model_inputs"
    sam2_output_root = report_root / "local_sam2_masks"

    source_rows = [
        row
        for row in read_csv(frames_path)
        if row["source_family"] == "ground_truth_ripe_track"
    ]
    if not source_rows:
        raise RuntimeError("No Danone ground-truth track observations were found")

    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in source_rows:
        key = (row["video_id"], row["item_id"], row["source_track_id"])
        grouped.setdefault(key, []).append(row)

    physical_ids = {item_id for _, item_id, _ in grouped}
    if len(physical_ids) != EXPECTED_PHYSICAL_BERRIES:
        raise RuntimeError(
            f"Expected {EXPECTED_PHYSICAL_BERRIES} physical berries, found {len(physical_ids)}"
        )
    if len(grouped) != EXPECTED_TRACK_FRAGMENTS:
        raise RuntimeError(
            f"Expected {EXPECTED_TRACK_FRAGMENTS} track fragments, found {len(grouped)}"
        )

    pilot_mapping = read_csv(pilot_mapping_path)
    pilot_ids: dict[tuple[str, str], int] = {}
    pilot_items: set[str] = set()
    for row in pilot_mapping:
        key = (row["video_id"], row["source_track_ids"])
        pilot_ids[key] = int(row["track_id"])
        pilot_items.add(row["source_item_id"])
    if len(pilot_ids) != 10 or set(pilot_ids.values()) != set(range(1, 11)):
        raise RuntimeError("Pilot mapping must preserve synthetic track IDs 1 through 10")

    def fragment_sort_key(key: tuple[str, str, str]) -> tuple[int, str, int]:
        rows = grouped[key]
        return (int(rows[0]["video_order"]), key[1], numeric_label(key[2]))

    assigned_ids = dict(pilot_ids)
    next_track_id = 11
    for video_id, _, source_track_id in sorted(grouped, key=fragment_sort_key):
        key = (video_id, source_track_id)
        if key not in assigned_ids:
            assigned_ids[key] = next_track_id
            next_track_id += 1
    if set(assigned_ids.values()) != set(range(1, EXPECTED_TRACK_FRAGMENTS + 1)):
        raise RuntimeError("Synthetic track IDs are not a complete stable 1..123 sequence")

    mapping_rows: list[dict[str, Any]] = []
    prepared_rows: list[dict[str, Any]] = []
    physical_rows: dict[str, dict[str, Any]] = {}
    video_paths: dict[str, Path] = {}
    for key in sorted(grouped, key=fragment_sort_key):
        video_id, item_id, source_track_id = key
        observations = sorted(grouped[key], key=lambda row: int(row["source_frame_index"]))
        synthetic_track_id = assigned_ids[(video_id, source_track_id)]
        video_path = (PROJECT_ROOT / observations[0]["video_path"]).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        video_paths[video_id] = video_path
        mapping_rows.append(
            {
                "physical_berry_id": item_id,
                "video_id": video_id,
                "track_id": synthetic_track_id,
                "track_label": source_track_id,
                "source_item_id": item_id,
                "source_track_id": source_track_id,
                "observation_count": len(observations),
                "pilot_checkpoint_reused": int(item_id in pilot_items),
            }
        )
        physical = physical_rows.setdefault(
            item_id,
            {
                "physical_berry_id": item_id,
                "video_order": int(observations[0]["video_order"]),
                "video_id": video_id,
                "source_track_ids": [],
                "synthetic_track_ids": [],
                "observation_count": 0,
                "pilot_checkpoint_reused": int(item_id in pilot_items),
            },
        )
        physical["source_track_ids"].append(source_track_id)
        physical["synthetic_track_ids"].append(str(synthetic_track_id))
        physical["observation_count"] += len(observations)

        for row in observations:
            prepared_rows.append(
                {
                    "video_id": video_id,
                    "frame_index": int(row["source_frame_index"]),
                    "track_id": synthetic_track_id,
                    "track_label": source_track_id,
                    "confidence": 1.0,
                    "x1": float(row["source_x1"]),
                    "y1": float(row["source_y1"]),
                    "x2": float(row["source_x2"]),
                    "y2": float(row["source_y2"]),
                    "timestamp_seconds": float(row["source_time_s"]),
                    "physical_berry_id": item_id,
                    "source_item_id": item_id,
                    "source_track_id": source_track_id,
                    "source_observation_id": row["observation_id"],
                    "annotation_source": "clean_july30_label_studio_ground_truth",
                    "confidence_source": "uniform_manual_annotation_no_detector_score",
                }
            )

    physical_manifest = []
    for row in sorted(
        physical_rows.values(),
        key=lambda item: (item["video_order"], item["physical_berry_id"]),
    ):
        finalized = dict(row)
        finalized["source_track_ids"] = ";".join(row["source_track_ids"])
        finalized["synthetic_track_ids"] = ";".join(row["synthetic_track_ids"])
        physical_manifest.append(finalized)

    all_tracks_path = input_root / "all_ground_truth_tracks.csv"
    mapping_path = input_root / "mapping.csv"
    physical_path = input_root / "physical_berries.csv"
    write_csv(all_tracks_path, prepared_rows, TRACK_FIELDS)
    write_csv(mapping_path, mapping_rows, list(mapping_rows[0]))
    write_csv(physical_path, physical_manifest, list(physical_manifest[0]))

    source_configs = []
    by_video_root = input_root / "tracks_by_video"
    for video_id in sorted(
        video_paths,
        key=lambda value: min(
            int(row["video_order"]) for row in source_rows if row["video_id"] == value
        ),
    ):
        tracks_path = by_video_root / f"{video_id}.csv"
        write_csv(
            tracks_path,
            [row for row in prepared_rows if row["video_id"] == video_id],
            TRACK_FIELDS,
        )
        source_configs.append(
            {
                "video_id": video_id,
                "video": os.path.relpath(video_paths[video_id], input_root),
                "tracks_csv": os.path.relpath(tracks_path, input_root),
            }
        )

    source_config_path = input_root / "source_config_all_views.json"
    source_config_path.write_text(
        json.dumps(
            {"mapping_csv": mapping_path.name, "sources": source_configs},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    copied_checkpoints, copied_masks = copy_pilot_checkpoints(
        pilot_sam2_root,
        sam2_output_root,
    )
    if copied_checkpoints != 10:
        raise RuntimeError(f"Expected 10 copied pilot checkpoints, found {copied_checkpoints}")

    first_remaining = next(
        row for row in physical_manifest if not row["pilot_checkpoint_reused"]
    )
    manifest = {
        "status": "prepared_for_one_berry_at_a_time_sam2",
        "source_bucket": "danone",
        "annotation_policy": "clean_july30_label_studio_ground_truth_only",
        "detector_tracker_outputs_used": False,
        "physical_berry_count": len(physical_manifest),
        "track_fragment_count": len(mapping_rows),
        "observation_count": len(prepared_rows),
        "pilot_physical_berries_reused": len(pilot_items),
        "pilot_track_checkpoints_copied": copied_checkpoints,
        "pilot_mask_files_copied": copied_masks,
        "first_unfinished_physical_berry_id": first_remaining["physical_berry_id"],
        "first_unfinished_video_id": first_remaining["video_id"],
        "first_unfinished_synthetic_track_ids": first_remaining["synthetic_track_ids"],
        "source_config": str(source_config_path),
        "mapping_csv": str(mapping_path),
        "physical_berries_csv": str(physical_path),
        "sam2_output_root": str(sam2_output_root),
    }
    report_root.mkdir(parents=True, exist_ok=True)
    (report_root / "PREPARED.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-csv", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--pilot-mapping-csv", type=Path, default=DEFAULT_PILOT_MAPPING)
    parser.add_argument("--pilot-sam2-root", type=Path, default=DEFAULT_PILOT_SAM2)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
