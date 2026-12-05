#!/usr/bin/env python3
"""Build validated track-to-physical-measurement tables for the October videos."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKING_ROOT = PROJECT_ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
OUTPUT_ROOT = TRACKING_ROOT / "recorded_weight_volume_matches"

MEASUREMENTS = [
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_001",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [298],
        "recorded_weight_g": 24.5,
        "recorded_volume_ml": 26.3,
    },
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_002",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [456],
        "recorded_weight_g": 26.2,
        "recorded_volume_ml": 29.5,
    },
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_003",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [338],
        "recorded_weight_g": 24.0,
        "recorded_volume_ml": 25.4,
    },
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_004",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [1342],
        "recorded_weight_g": 19.8,
        "recorded_volume_ml": 21.1,
    },
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_005",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [1783],
        "recorded_weight_g": 20.6,
        "recorded_volume_ml": 21.5,
    },
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_006",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [1899],
        "recorded_weight_g": 30.4,
        "recorded_volume_ml": None,
    },
    {
        "physical_berry_id": "PXL_20261002_233318021_BERRY_007",
        "video_id": "PXL_20261002_233318021",
        "track_ids": [2018],
        "recorded_weight_g": 25.2,
        "recorded_volume_ml": 26.9,
    },
    {
        "physical_berry_id": "PXL_20261002_234559551_BERRY_001",
        "video_id": "PXL_20261002_234559551",
        "track_ids": [659, 1380],
        "recorded_weight_g": 18.6,
        "recorded_volume_ml": 19.3,
    },
    {
        "physical_berry_id": "PXL_20261002_234559551_BERRY_002",
        "video_id": "PXL_20261002_234559551",
        "track_ids": [384, 1418],
        "recorded_weight_g": 28.0,
        "recorded_volume_ml": 30.2,
    },
    {
        "physical_berry_id": "PXL_20261002_234559551_BERRY_003",
        "video_id": "PXL_20261002_234559551",
        "track_ids": [828],
        "recorded_weight_g": 29.5,
        "recorded_volume_ml": 31.5,
    },
    {
        "physical_berry_id": "PXL_20261002_234559551_BERRY_004",
        "video_id": "PXL_20261002_234559551",
        "track_ids": [2095, 2458, 3014],
        "recorded_weight_g": 25.0,
        "recorded_volume_ml": 27.5,
    },
]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def join_track_ids(track_ids: list[int]) -> str:
    return ";".join(f"ID{track_id}" for track_id in track_ids)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries_by_video: dict[str, tuple[list[str], list[dict[str, str]]]] = {}
    track_lookup: dict[tuple[str, int], dict[str, str]] = {}
    for video_id in sorted({str(row["video_id"]) for row in MEASUREMENTS}):
        fields, summaries = read_csv(TRACKING_ROOT / video_id / "raw_botsort_track_summary.csv")
        summaries_by_video[video_id] = (fields, summaries)
        for summary in summaries:
            key = (video_id, int(summary["track_id"]))
            if key in track_lookup:
                raise ValueError(f"Duplicate raw track: {key}")
            track_lookup[key] = summary

    physical_rows: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    measurement_by_track: dict[tuple[str, int], dict[str, Any]] = {}
    seen_physical_ids: set[str] = set()
    for measurement in MEASUREMENTS:
        physical_id = str(measurement["physical_berry_id"])
        video_id = str(measurement["video_id"])
        track_ids = [int(track_id) for track_id in measurement["track_ids"]]
        weight = float(measurement["recorded_weight_g"])
        volume_value = measurement["recorded_volume_ml"]
        volume = float(volume_value) if volume_value is not None else None
        if physical_id in seen_physical_ids:
            raise ValueError(f"Duplicate physical berry ID: {physical_id}")
        seen_physical_ids.add(physical_id)
        if weight <= 0 or (volume is not None and volume <= 0):
            raise ValueError(f"Non-positive measurement for {physical_id}")

        density = weight / volume if volume is not None else None
        physical_rows.append(
            {
                "physical_berry_id": physical_id,
                "video_id": video_id,
                "track_ids": join_track_ids(track_ids),
                "track_fragment_count": len(track_ids),
                "recorded_weight_g": weight,
                "recorded_volume_ml": "" if volume is None else volume,
                "volume_measurement_status": "not_taken" if volume is None else "measured",
                "measured_density_g_per_ml": "" if density is None else density,
                "measurement_source": "user_recorded_physical_measurement",
            }
        )

        for track_id in track_ids:
            key = (video_id, track_id)
            if key not in track_lookup:
                raise ValueError(f"Measurement references missing raw track: {key}")
            if key in measurement_by_track:
                raise ValueError(f"Track mapped to multiple physical berries: {key}")
            measurement_by_track[key] = measurement
            summary = track_lookup[key]
            mapping_rows.append(
                {
                    "physical_berry_id": physical_id,
                    "video_id": video_id,
                    "track_id": track_id,
                    "track_label": summary["track_label"],
                    "same_berry_track_ids": join_track_ids(track_ids),
                    "track_fragment_count": len(track_ids),
                    "recorded_weight_g": weight,
                    "recorded_volume_ml": "" if volume is None else volume,
                    "volume_measurement_status": "not_taken" if volume is None else "measured",
                    "start_frame_index": summary["start_frame_index"],
                    "end_frame_index": summary["end_frame_index"],
                    "start_time_seconds": summary["start_time_seconds"],
                    "end_time_seconds": summary["end_time_seconds"],
                    "unique_frame_count": summary["unique_frame_count"],
                    "max_confidence": summary["max_confidence"],
                    "mean_confidence": summary["mean_confidence"],
                    "measurement_unit_note": "grams and milliliters",
                }
            )

    inventory_rows: list[dict[str, Any]] = []
    for video_id, (summary_fields, summaries) in summaries_by_video.items():
        for summary in summaries:
            track_id = int(summary["track_id"])
            measurement = measurement_by_track.get((video_id, track_id))
            inventory_row: dict[str, Any] = dict(summary)
            if measurement is None:
                inventory_row.update(
                    {
                        "measurement_match_status": "unmatched",
                        "physical_berry_id": "",
                        "same_berry_track_ids": "",
                        "recorded_weight_g": "",
                        "recorded_volume_ml": "",
                        "volume_measurement_status": "",
                    }
                )
            else:
                track_ids = [int(value) for value in measurement["track_ids"]]
                volume_value = measurement["recorded_volume_ml"]
                inventory_row.update(
                    {
                        "measurement_match_status": "matched",
                        "physical_berry_id": measurement["physical_berry_id"],
                        "same_berry_track_ids": join_track_ids(track_ids),
                        "recorded_weight_g": measurement["recorded_weight_g"],
                        "recorded_volume_ml": "" if volume_value is None else volume_value,
                        "volume_measurement_status": (
                            "not_taken" if volume_value is None else "measured"
                        ),
                    }
                )
            inventory_rows.append(inventory_row)

    physical_fields = [
        "physical_berry_id",
        "video_id",
        "track_ids",
        "track_fragment_count",
        "recorded_weight_g",
        "recorded_volume_ml",
        "volume_measurement_status",
        "measured_density_g_per_ml",
        "measurement_source",
    ]
    mapping_fields = [
        "physical_berry_id",
        "video_id",
        "track_id",
        "track_label",
        "same_berry_track_ids",
        "track_fragment_count",
        "recorded_weight_g",
        "recorded_volume_ml",
        "volume_measurement_status",
        "start_frame_index",
        "end_frame_index",
        "start_time_seconds",
        "end_time_seconds",
        "unique_frame_count",
        "max_confidence",
        "mean_confidence",
        "measurement_unit_note",
    ]
    first_summary_fields = next(iter(summaries_by_video.values()))[0]
    inventory_fields = first_summary_fields + [
        "measurement_match_status",
        "physical_berry_id",
        "same_berry_track_ids",
        "recorded_weight_g",
        "recorded_volume_ml",
        "volume_measurement_status",
    ]
    write_csv(OUTPUT_ROOT / "physical_berry_measurements.csv", physical_fields, physical_rows)
    write_csv(OUTPUT_ROOT / "track_to_measurement_mapping.csv", mapping_fields, mapping_rows)
    write_csv(OUTPUT_ROOT / "all_raw_tracks_measurement_inventory.csv", inventory_fields, inventory_rows)

    undetected_fields = [
        "physical_berry_id",
        "video_id",
        "recorded_weight_g",
        "recorded_volume_ml",
        "volume_measurement_status",
        "reported_ripeness",
        "detector_result",
        "manual_frame_or_time_location",
        "manual_box_or_mask_status",
        "weight_model_use",
        "detector_metric_use",
    ]
    undetected_rows = [
        {
            "physical_berry_id": f"UNDETECTED_BERRY_{index:03d}",
            "reported_ripeness": "not_fully_ripe",
            "detector_result": "not_detected",
            "manual_box_or_mask_status": "not_planned",
            "weight_model_use": "excluded_no_visual_localization",
            "detector_metric_use": "exclude_if_outside_ripe_only_detection_policy",
        }
        for index in range(1, 4)
    ]
    write_csv(
        OUTPUT_ROOT / "undetected_berry_measurement_template.csv",
        undetected_fields,
        undetected_rows,
    )

    known_volumes = [row for row in physical_rows if row["recorded_volume_ml"] != ""]
    summary = {
        "unique_physical_berries_with_weight": len(physical_rows),
        "unique_physical_berries_with_volume": len(known_volumes),
        "matched_raw_track_ids": len(mapping_rows),
        "raw_tracks_across_both_videos": len(inventory_rows),
        "unmatched_raw_tracks": sum(
            row["measurement_match_status"] == "unmatched" for row in inventory_rows
        ),
        "multi_fragment_physical_berries": sum(
            int(row["track_fragment_count"]) > 1 for row in physical_rows
        ),
        "undetected_berry_records_excluded": 3,
        "missing_values_are_blank_not_zero": True,
        "required_split_group": "physical_berry_id",
    }
    (OUTPUT_ROOT / "measurement_match_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    readme = """# Recorded Weight and Volume Matches

These tables link user-recorded physical measurements to the raw BoT-SORT
tracks from the two color-managed October videos.

## Canonical tables

- `physical_berry_measurements.csv`: one row per unique physical berry. Use this
  table for calibration targets and berry-level evaluation.
- `track_to_measurement_mapping.csv`: one row per matched BoT-SORT track
  fragment. Multiple rows may point to the same physical berry.
- `all_raw_tracks_measurement_inventory.csv`: all 81 raw tracks, with blanks for
  tracks that do not have recorded measurements.
- `undetected_berry_measurement_template.csv`: three undetected, not-fully-ripe
  physical berries retained only as an exclusion record.

## Leakage rule

Always group train/validation/test splits by `physical_berry_id`. Never treat
multiple track IDs for the same berry as independent samples, and never place
fragments of one berry in different splits.

## Missing data

Missing measurements are blank, not zero. `ID1899` has a valid weight but its
volume status is `not_taken`, so it may supervise weight but not volume.

## Undetected berries

The three undetected berries have no track IDs or localized visual inputs. The
user chose not to create manual boxes or masks, so they are excluded from weight
and volume modeling. Because they were reported as not fully ripe and the
detector follows a ripe-only policy, they are also excluded from detector
false-negative metrics when outside that policy.
"""
    (OUTPUT_ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved measurement tables to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
