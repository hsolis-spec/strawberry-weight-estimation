#!/usr/bin/env python3
"""Build the reviewed GoodFarms physical-berry manifest.

The reviewed detector inventory is track-based. This script applies the known
track-fragment merges, preserves the ten existing pilot IDs, and assigns stable
IDs to every remaining physical-berry observation.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_ROOT = ROOT / "reports/goodfarms_pseudo_label_corpus_nov24"
MODEL_IDS = (
    "cat3_vggt_voxel096_affine__density02",
    "cat3_vggt_voxel128_affine__density04",
    "cat3_vggt_voxel160_affine__density04",
)
KNOWN_FRAGMENT_MERGES = (
    ("PXL_20261002_234559551", ("659", "1380")),
    ("PXL_20261002_234559551", ("384", "1418")),
    ("PXL_20261002_234559551", ("2095", "2458", "3014")),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def track_sort_value(track_id: str) -> tuple[int, str]:
    try:
        return (int(track_id), "")
    except ValueError:
        return (10**12, track_id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_CORPUS_ROOT / "physical_berry_manifest",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_root = args.corpus_root.resolve()
    output_root = args.output_root.resolve()
    pruned_root = corpus_root / "pruned_tracks"

    inventory = read_csv(pruned_root / "retained_track_inventory.csv")
    boxes = read_csv(pruned_root / "retained_tracked_boxes.csv")
    pilots = read_csv(pruned_root / "pilot_sample_10.csv")
    exclusions = read_csv(pruned_root / "false_positive_exclusions.csv")
    pilot_predictions = read_csv(
        corpus_root
        / "vggt_affine_comparison"
        / "goodfarms_10berry_vggt_affine_predictions.csv"
    )

    inventory_by_key = {(row["video_id"], row["track_id"]): row for row in inventory}
    if len(inventory_by_key) != len(inventory):
        raise ValueError("Retained inventory contains duplicate video/track keys")

    excluded_keys = {(row["video_id"], row["track_label"]) for row in exclusions}
    retained_exclusions = [
        key
        for key, row in inventory_by_key.items()
        if (row["video_id"], row["track_label"]) in excluded_keys
    ]
    if retained_exclusions:
        raise ValueError(f"Excluded tracks remain in retained inventory: {retained_exclusions}")

    merged_key_sets: list[set[tuple[str, str]]] = []
    merged_key_lookup: dict[tuple[str, str], int] = {}
    for merge_index, (video_id, track_ids) in enumerate(KNOWN_FRAGMENT_MERGES):
        keys = {(video_id, track_id) for track_id in track_ids}
        missing = sorted(keys - inventory_by_key.keys())
        if missing:
            raise ValueError(f"Known merge tracks are missing: {missing}")
        for key in keys:
            if key in merged_key_lookup:
                raise ValueError(f"Track appears in more than one merge: {key}")
            merged_key_lookup[key] = merge_index
        merged_key_sets.append(keys)

    groups: list[set[tuple[str, str]]] = list(merged_key_sets)
    groups.extend(
        {key} for key in inventory_by_key if key not in merged_key_lookup
    )

    pilot_id_by_key = {
        (row["video_id"], row["track_id"]): row["pilot_berry_id"] for row in pilots
    }
    if set(pilot_id_by_key) - set(inventory_by_key):
        raise ValueError("Pilot sample contains tracks outside the retained inventory")

    prediction_values: dict[str, dict[str, float]] = defaultdict(dict)
    for row in pilot_predictions:
        prediction_values[row["pilot_berry_id"]][row["candidate_id"]] = float(
            row["predicted_weight_g"]
        )
    for pilot_id in pilot_id_by_key.values():
        if set(prediction_values[pilot_id]) != set(MODEL_IDS):
            raise ValueError(f"Pilot {pilot_id} does not have all three frozen predictions")

    def group_sort_key(group: set[tuple[str, str]]) -> tuple[object, ...]:
        rows = [inventory_by_key[key] for key in group]
        return (
            rows[0]["video_id"],
            min(int(row["start_frame_index"]) for row in rows),
            min(track_sort_value(row["track_id"]) for row in rows),
        )

    groups.sort(key=group_sort_key)
    group_pilot_ids: dict[int, str] = {}
    for index, group in enumerate(groups):
        found = {pilot_id_by_key[key] for key in group if key in pilot_id_by_key}
        if len(found) > 1:
            raise ValueError(f"Physical group contains multiple pilot IDs: {found}")
        if found:
            group_pilot_ids[index] = found.pop()

    used_ids = set(group_pilot_ids.values())
    if used_ids != {f"GF{index:02d}" for index in range(1, 11)}:
        raise ValueError(f"Unexpected pilot IDs: {sorted(used_ids)}")

    physical_id_by_group: dict[int, str] = dict(group_pilot_ids)
    next_id = 11
    for index in range(len(groups)):
        if index in physical_id_by_group:
            continue
        candidate = f"GF{next_id:02d}"
        while candidate in used_ids:
            next_id += 1
            candidate = f"GF{next_id:02d}"
        physical_id_by_group[index] = candidate
        used_ids.add(candidate)
        next_id += 1

    boxes_by_key: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in boxes:
        key = (row["video_id"], row["track_id"])
        if key not in inventory_by_key:
            raise ValueError(f"Tracked-box row has no retained inventory track: {key}")
        boxes_by_key[key].append(row)

    berry_rows: list[dict[str, object]] = []
    track_rows: list[dict[str, object]] = []
    group_index_by_key: dict[tuple[str, str], int] = {}
    for group_index, group in enumerate(groups):
        physical_id = physical_id_by_group[group_index]
        ordered_keys = sorted(group, key=lambda key: track_sort_value(key[1]))
        source_rows = [inventory_by_key[key] for key in ordered_keys]
        video_ids = {row["video_id"] for row in source_rows}
        if len(video_ids) != 1:
            raise ValueError(f"Physical group crosses videos: {ordered_keys}")
        video_id = next(iter(video_ids))
        group_boxes = [row for key in ordered_keys for row in boxes_by_key[key]]
        unique_frames = {int(row["frame_index"]) for row in group_boxes}
        unique_frame_count = len(unique_frames)
        short_track = unique_frame_count < 8
        pilot_id = group_pilot_ids.get(group_index, "")
        component_values = prediction_values.get(pilot_id, {})
        pseudo_weight = (
            statistics.fmean(component_values.values()) if component_values else None
        )
        processing_videos = {row["processing_video"] for row in source_rows}
        review_videos = {row["review_video"] for row in source_rows}
        if len(processing_videos) != 1 or len(review_videos) != 1:
            raise ValueError(f"Inconsistent video paths in group {physical_id}")

        berry_rows.append(
            {
                "physical_berry_id": physical_id,
                "label_status": "pilot_labeled" if pilot_id else "unlabeled",
                "video_id": video_id,
                "track_ids": ";".join(key[1] for key in ordered_keys),
                "track_labels": ";".join(inventory_by_key[key]["track_label"] for key in ordered_keys),
                "track_fragment_count": len(ordered_keys),
                "known_fragment_merge": len(ordered_keys) > 1,
                "start_frame_index": min(int(row["start_frame_index"]) for row in source_rows),
                "end_frame_index": max(int(row["end_frame_index"]) for row in source_rows),
                "start_time_seconds": min(float(row["start_time_seconds"]) for row in source_rows),
                "end_time_seconds": max(float(row["end_time_seconds"]) for row in source_rows),
                "unique_frame_count": unique_frame_count,
                "observation_count": len(group_boxes),
                "short_track": short_track,
                "requested_view_count": 8,
                "duplicated_view_count": max(0, 8 - unique_frame_count),
                "view_policy": (
                    "all_unique_then_deterministic_even_repetition"
                    if short_track
                    else "reject_clipped_then_uniform_time_fragment_coverage"
                ),
                "pseudo_label_reliability": "low" if short_track else "standard",
                "pseudo_weight_g": "" if pseudo_weight is None else pseudo_weight,
                "voxel096_weight_g": "" if not component_values else component_values[MODEL_IDS[0]],
                "voxel128_weight_g": "" if not component_values else component_values[MODEL_IDS[1]],
                "voxel160_weight_g": "" if not component_values else component_values[MODEL_IDS[2]],
                "pseudo_label_model": (
                    "mean_vggt_voxel096_128_160_affine" if pseudo_weight is not None else ""
                ),
                "weight_below_0_g": "" if pseudo_weight is None else pseudo_weight < 0,
                "weight_above_65_g": "" if pseudo_weight is None else pseudo_weight > 65,
                "processing_video": next(iter(processing_videos)),
                "review_video": next(iter(review_videos)),
            }
        )

        for key in ordered_keys:
            group_index_by_key[key] = group_index
            row = inventory_by_key[key]
            track_rows.append(
                {
                    "physical_berry_id": physical_id,
                    "label_status": "pilot_labeled" if pilot_id else "unlabeled",
                    "video_id": row["video_id"],
                    "track_id": row["track_id"],
                    "track_label": row["track_label"],
                    "raw_tracker_id": row["raw_tracker_id"],
                    "known_fragment_merge": len(ordered_keys) > 1,
                    "fragment_index": ordered_keys.index(key) + 1,
                    "fragment_count": len(ordered_keys),
                    "unique_frame_count": row["unique_frame_count"],
                    "observation_count": row["observation_count"],
                    "processing_video": row["processing_video"],
                    "review_video": row["review_video"],
                }
            )

    for row in boxes:
        key = (row["video_id"], row["track_id"])
        group_index = group_index_by_key[key]
        row["physical_berry_id"] = physical_id_by_group[group_index]

    berry_fields = list(berry_rows[0])
    track_fields = list(track_rows[0])
    box_fields = list(boxes[0])
    write_csv(output_root / "physical_berry_manifest.csv", berry_rows, berry_fields)
    write_csv(output_root / "track_to_physical_berry_mapping.csv", track_rows, track_fields)
    write_csv(output_root / "physical_berry_tracked_boxes.csv", boxes, box_fields)

    boxes_by_video_paths: dict[str, Path] = {}
    for video_id in sorted({row["video_id"] for row in boxes}):
        video_path = output_root / "tracked_boxes_by_video" / f"{video_id}.csv"
        write_csv(
            video_path,
            [row for row in boxes if row["video_id"] == video_id],
            box_fields,
        )
        boxes_by_video_paths[video_id] = video_path

    unlabeled_track_rows = [
        {
            "physical_berry_id": row["physical_berry_id"],
            "video_id": row["video_id"],
            "track_id": row["track_id"],
            "track_label": row["track_label"],
        }
        for row in track_rows
        if row["label_status"] == "unlabeled"
    ]
    unlabeled_mapping_path = output_root / "unlabeled_sam2_track_mapping.csv"
    write_csv(
        unlabeled_mapping_path,
        unlabeled_track_rows,
        ["physical_berry_id", "video_id", "track_id", "track_label"],
    )
    source_config_path = output_root / "unlabeled_sam2_source_config.json"
    source_config = {
        "mapping_csv": str(unlabeled_mapping_path),
        "sources": [],
    }
    for video_id in sorted({row["video_id"] for row in unlabeled_track_rows}):
        source_row = next(row for row in berry_rows if row["video_id"] == video_id)
        source_config["sources"].append(
            {
                "video_id": video_id,
                "video": source_row["processing_video"],
                "tracks_csv": str(boxes_by_video_paths[video_id]),
            }
        )
    source_config_path.write_text(json.dumps(source_config, indent=2) + "\n")

    labeled = [row for row in berry_rows if row["label_status"] == "pilot_labeled"]
    unlabeled = [row for row in berry_rows if row["label_status"] == "unlabeled"]
    short = [row for row in berry_rows if row["short_track"]]
    summary = {
        "schema_version": "goodfarms_physical_berry_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "corpus_root": str(corpus_root),
        "counts": {
            "tracks_before_review_pruning": len(inventory) + len(exclusions),
            "reviewed_false_positive_tracks": len(exclusions),
            "retained_track_ids": len(inventory),
            "known_fragment_merge_groups": len(KNOWN_FRAGMENT_MERGES),
            "track_ids_in_known_merges": sum(len(group[1]) for group in KNOWN_FRAGMENT_MERGES),
            "physical_berry_observations": len(berry_rows),
            "pilot_labeled_berries": len(labeled),
            "unlabeled_berries": len(unlabeled),
            "standard_8view_berries": len(berry_rows) - len(short),
            "short_track_berries": len(short),
            "unlabeled_standard_8view_berries": sum(
                row["label_status"] == "unlabeled" and not row["short_track"]
                for row in berry_rows
            ),
            "unlabeled_short_track_berries": sum(
                row["label_status"] == "unlabeled" and row["short_track"]
                for row in berry_rows
            ),
        },
        "known_fragment_merges": [
            {"video_id": video_id, "track_ids": list(track_ids)}
            for video_id, track_ids in KNOWN_FRAGMENT_MERGES
        ],
        "short_track_policy": {
            "included_in_labeling_corpus": True,
            "requested_view_count": 8,
            "repetition_method": "ordered nearest-index repetition to eight views",
            "reliability_flag": "low",
        },
        "pseudo_label_policy": {
            "component_candidates": list(MODEL_IDS),
            "ensemble": "unweighted arithmetic mean of available three frozen predictions",
            "pilot_predictions_are_reused": True,
        },
        "outputs": {
            "physical_berry_manifest": str(output_root / "physical_berry_manifest.csv"),
            "track_mapping": str(output_root / "track_to_physical_berry_mapping.csv"),
            "tracked_boxes": str(output_root / "physical_berry_tracked_boxes.csv"),
            "tracked_boxes_by_video": {
                video_id: str(path) for video_id, path in boxes_by_video_paths.items()
            },
            "unlabeled_sam2_mapping": str(unlabeled_mapping_path),
            "unlabeled_sam2_source_config": str(source_config_path),
        },
    }
    if summary["counts"] != {
        "tracks_before_review_pruning": 134,
        "reviewed_false_positive_tracks": 5,
        "retained_track_ids": 129,
        "known_fragment_merge_groups": 3,
        "track_ids_in_known_merges": 7,
        "physical_berry_observations": 125,
        "pilot_labeled_berries": 10,
        "unlabeled_berries": 115,
        "standard_8view_berries": 87,
        "short_track_berries": 38,
        "unlabeled_standard_8view_berries": 77,
        "unlabeled_short_track_berries": 38,
    }:
        raise ValueError(f"Unexpected final counts: {summary['counts']}")

    with (output_root / "manifest_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(json.dumps(summary["counts"], indent=2))


if __name__ == "__main__":
    main()
