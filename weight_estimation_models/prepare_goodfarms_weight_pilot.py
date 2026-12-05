#!/usr/bin/env python3
"""Prune reviewed GoodFarms tracks and select a reproducible 10-track pilot."""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/goodfarms_pseudo_label_corpus_nov24/pruned_tracks"
SEED = 20261124
MIN_PILOT_FRAMES = 8

SOURCES = [
    {
        "video_id": "PXL_20261002_233318021",
        "summary": ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/PXL_20261002_233318021/raw_botsort_track_summary.csv",
        "boxes": ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/PXL_20261002_233318021/raw_botsort_tracked_boxes.csv",
        "processing_video": ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/PXL_20261002_233318021/PXL_20261002_233318021_HLG_to_SDR.m4v",
        "review_video": ROOT / "reports/goodfarms_pseudo_label_corpus_nov24/tracking_review/01_PXL_20261002_233318021_tracked_review.mp4",
    },
    {
        "video_id": "PXL_20261002_234559551",
        "summary": ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/PXL_20261002_234559551/raw_botsort_track_summary.csv",
        "boxes": ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/PXL_20261002_234559551/raw_botsort_tracked_boxes.csv",
        "processing_video": ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/PXL_20261002_234559551/PXL_20261002_234559551_HLG_to_SDR.m4v",
        "review_video": ROOT / "reports/goodfarms_pseudo_label_corpus_nov24/tracking_review/02_PXL_20261002_234559551_tracked_review.mp4",
    },
    {
        "video_id": "PXL_20261002_235052302",
        "summary": ROOT / "reports/curiosity_tracking_PXL_20261002_235052302_oct13/PXL_20261002_235052302/track_summary.csv",
        "boxes": ROOT / "reports/curiosity_tracking_PXL_20261002_235052302_oct13/PXL_20261002_235052302/tracked_boxes.csv",
        "processing_video": ROOT / "reports/curiosity_tracking_PXL_20261002_235052302_oct13/video_ingestion/PXL_20261002_235052302/PXL_20261002_235052302_rec709_sdr.m4v",
        "review_video": ROOT / "reports/goodfarms_pseudo_label_corpus_nov24/tracking_review/03_PXL_20261002_235052302_tracked_review.mp4",
    },
]

EXCLUSIONS = {
    ("PXL_20261002_233318021", "ID3176"): "reviewed_not_strawberry",
    ("PXL_20261002_233318021", "ID3701"): "reviewed_not_strawberry",
    ("PXL_20261002_234559551", "ID434"): "reviewed_not_strawberry",
    ("PXL_20261002_234559551", "ID650"): "reviewed_not_strawberry",
    ("PXL_20261002_235052302", "T044"): "reviewed_not_strawberry",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    source_by_video = {source["video_id"]: source for source in SOURCES}
    summaries: list[dict[str, object]] = []
    boxes: list[dict[str, object]] = []

    for source in SOURCES:
        for required in (source["summary"], source["boxes"], source["processing_video"], source["review_video"]):
            if not required.is_file():
                raise FileNotFoundError(required)

        for row in read_csv(source["summary"]):
            if row["video_id"] != source["video_id"]:
                raise ValueError(f"Unexpected video_id in {source['summary']}: {row['video_id']}")
            item: dict[str, object] = dict(row)
            item["processing_video"] = str(source["processing_video"])
            item["review_video"] = str(source["review_video"])
            summaries.append(item)

        for row in read_csv(source["boxes"]):
            if row["video_id"] != source["video_id"]:
                raise ValueError(f"Unexpected video_id in {source['boxes']}: {row['video_id']}")
            item = dict(row)
            item["processing_video"] = str(source["processing_video"])
            boxes.append(item)

    summary_keys = [(str(row["video_id"]), str(row["track_label"])) for row in summaries]
    if len(summary_keys) != len(set(summary_keys)):
        raise ValueError("Track labels are not unique within video")
    missing = sorted(set(EXCLUSIONS) - set(summary_keys))
    if missing:
        raise ValueError(f"Reviewed exclusions missing from summaries: {missing}")

    retained = [row for row in summaries if (str(row["video_id"]), str(row["track_label"])) not in EXCLUSIONS]
    retained_keys = {(str(row["video_id"]), str(row["track_label"])) for row in retained}
    retained_boxes = [row for row in boxes if (str(row["video_id"]), str(row["track_label"])) in retained_keys]
    box_keys = {(str(row["video_id"]), str(row["track_label"])) for row in retained_boxes}
    if retained_keys != box_keys:
        raise ValueError(f"Summary/box key mismatch: {sorted(retained_keys ^ box_keys)}")

    eligible = [row for row in retained if int(str(row["unique_frame_count"])) >= MIN_PILOT_FRAMES]
    if len(eligible) < 10:
        raise ValueError("Fewer than 10 VGGT-eligible retained tracks")
    rng = random.Random(SEED)
    selected = rng.sample(sorted(eligible, key=lambda row: (str(row["video_id"]), str(row["track_label"]))), 10)
    selected_keys = {(str(row["video_id"]), str(row["track_label"])) for row in selected}

    pilot_rows: list[dict[str, object]] = []
    for index, row in enumerate(selected, start=1):
        pilot_rows.append(
            {
                "pilot_berry_id": f"GF{index:02d}",
                "random_seed": SEED,
                "selection_pool": f"retained_tracks_with_at_least_{MIN_PILOT_FRAMES}_unique_frames",
                **row,
            }
        )
    pilot_boxes = [row for row in retained_boxes if (str(row["video_id"]), str(row["track_label"])) in selected_keys]
    pilot_id_by_key = {
        (str(row["video_id"]), str(row["track_label"])): str(row["pilot_berry_id"])
        for row in pilot_rows
    }
    for row in pilot_boxes:
        row["pilot_berry_id"] = pilot_id_by_key[(str(row["video_id"]), str(row["track_label"]))]

    exclusion_rows = [
        {
            "video_id": video_id,
            "track_label": track_label,
            "reason": reason,
        }
        for (video_id, track_label), reason in sorted(EXCLUSIONS.items())
    ]
    summary_fields = list(summaries[0])
    box_fields = list(boxes[0])
    pilot_fields = ["pilot_berry_id", "random_seed", "selection_pool"] + summary_fields
    pilot_box_fields = ["pilot_berry_id"] + box_fields

    write_csv(OUTPUT / "false_positive_exclusions.csv", exclusion_rows, ["video_id", "track_label", "reason"])
    write_csv(OUTPUT / "retained_track_inventory.csv", retained, summary_fields)
    write_csv(OUTPUT / "retained_tracked_boxes.csv", retained_boxes, box_fields)
    write_csv(OUTPUT / "pilot_sample_10.csv", pilot_rows, pilot_fields)
    write_csv(OUTPUT / "pilot_tracked_boxes.csv", pilot_boxes, pilot_box_fields)

    model_inputs = OUTPUT.parent / "model_inputs"
    mapping_rows = [
        {
            "physical_berry_id": row["pilot_berry_id"],
            "video_id": row["video_id"],
            "track_id": row["track_id"],
            "track_label": row["track_label"],
        }
        for row in pilot_rows
    ]
    write_csv(
        model_inputs / "mapping.csv",
        mapping_rows,
        ["physical_berry_id", "video_id", "track_id", "track_label"],
    )
    tracks_by_video = model_inputs / "tracks_by_video"
    sources_config: list[dict[str, str]] = []
    for video_id, source in source_by_video.items():
        current = [row for row in pilot_boxes if str(row["video_id"]) == video_id]
        if not current:
            continue
        tracks_path = tracks_by_video / f"{video_id}.csv"
        write_csv(tracks_path, current, pilot_box_fields)
        sources_config.append(
            {
                "video_id": video_id,
                "video": os.path.relpath(source["processing_video"], model_inputs),
                "tracks_csv": os.path.relpath(tracks_path, model_inputs),
            }
        )
    source_config = {
        "mapping_csv": "mapping.csv",
        "sources": sources_config,
    }
    model_inputs.mkdir(parents=True, exist_ok=True)
    (model_inputs / "source_config.json").write_text(
        json.dumps(source_config, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "status": "pilot_selected_inference_not_started",
        "random_seed": SEED,
        "sampling_method": "uniform sample without replacement from sorted eligible track keys",
        "eligibility_rule": f"review-retained track with at least {MIN_PILOT_FRAMES} unique frames",
        "reason_for_eligibility_rule": "all four pilot candidates must receive a viable multi-view VGGT input",
        "track_unit": "video-specific tracker observation; physical berries are not merged across videos",
        "counts": {
            "tracks_before_review_pruning": len(summaries),
            "reviewed_false_positive_tracks": len(EXCLUSIONS),
            "retained_tracks": len(retained),
            "eligible_tracks": len(eligible),
            "pilot_tracks": len(pilot_rows),
            "pilot_observations": len(pilot_boxes),
        },
        "sources": [
            {
                "video_id": source["video_id"],
                "summary": str(source["summary"]),
                "boxes": str(source["boxes"]),
                "processing_video": str(source["processing_video"]),
                "review_video": str(source["review_video"]),
            }
            for source in SOURCES
        ],
        "selected_tracks": [
            {
                "pilot_berry_id": row["pilot_berry_id"],
                "video_id": row["video_id"],
                "track_label": row["track_label"],
                "unique_frame_count": int(str(row["unique_frame_count"])),
            }
            for row in pilot_rows
        ],
        "outputs": {
            "retained_inventory": str(OUTPUT / "retained_track_inventory.csv"),
            "retained_boxes": str(OUTPUT / "retained_tracked_boxes.csv"),
            "pilot_sample": str(OUTPUT / "pilot_sample_10.csv"),
            "pilot_boxes": str(OUTPUT / "pilot_tracked_boxes.csv"),
            "model_mapping": str(model_inputs / "mapping.csv"),
            "model_source_config": str(model_inputs / "source_config.json"),
        },
    }
    (OUTPUT / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=2))
    for row in manifest["selected_tracks"]:
        print(f"{row['pilot_berry_id']}: {row['video_id']} / {row['track_label']} ({row['unique_frame_count']} frames)")


if __name__ == "__main__":
    main()
