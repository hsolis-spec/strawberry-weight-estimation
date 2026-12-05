"""Validate production-domain berry measurements, sessions, and tracker links."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Iterable


MEASUREMENT_FIELDS = {
    "physical_berry_id",
    "collection_session_id",
    "split_group_id",
    "measurement_order",
    "recorded_weight_g",
    "recorded_volume_ml",
    "volume_measurement_status",
    "video_id",
    "ripeness_notes",
    "quality_notes",
    "measurement_notes",
    "split",
}
SESSION_FIELDS = {
    "collection_session_id",
    "collection_date",
    "farm_id",
    "field_block",
    "row_id",
    "device",
    "video_id",
    "capture_mode",
    "fps",
    "resolution",
    "notes",
}
TRACK_FIELDS = {
    "physical_berry_id",
    "video_id",
    "track_id",
    "track_label",
    "match_status",
    "match_notes",
}
VOLUME_STATUSES = {"measured", "not_taken", "failed"}
SPLITS = {"", "calibration", "dev", "test"}
MATCH_STATUSES = {"matched", "partial", "ambiguous", "excluded"}


def read_csv(path: Path, required_fields: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = sorted(required_fields - fields)
        if missing:
            raise ValueError(f"{path}: missing columns: {', '.join(missing)}")
        return [
            {key: (value or "").strip() for key, value in row.items()}
            for row in reader
            if any((value or "").strip() for value in row.values())
        ]


def positive_number(value: str, label: str, errors: list[str]) -> float | None:
    try:
        parsed = float(value)
    except ValueError:
        errors.append(f"{label}: expected a number, got {value!r}")
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        errors.append(f"{label}: must be finite and greater than zero")
        return None
    return parsed


def duplicates(values: Iterable[str]) -> set[str]:
    seen: set[str] = set()
    repeated: set[str] = set()
    for value in values:
        if value in seen:
            repeated.add(value)
        seen.add(value)
    return repeated


def validate(
    measurements: list[dict[str, str]],
    sessions: list[dict[str, str]],
    tracks: list[dict[str, str]],
) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []

    berry_ids = [row["physical_berry_id"] for row in measurements]
    for berry_id in sorted(duplicates(berry_ids)):
        errors.append(f"duplicate physical_berry_id: {berry_id}")
    measurement_by_id = {row["physical_berry_id"]: row for row in measurements}

    weights: list[float] = []
    volumes: list[float] = []
    group_splits: dict[str, set[str]] = {}
    for index, row in enumerate(measurements, start=2):
        prefix = f"measurements row {index}"
        for field in ("physical_berry_id", "collection_session_id", "split_group_id", "video_id"):
            if not row[field]:
                errors.append(f"{prefix}: {field} is required")
        weight = positive_number(row["recorded_weight_g"], f"{prefix} recorded_weight_g", errors)
        if weight is not None:
            weights.append(weight)
        status = row["volume_measurement_status"]
        if status not in VOLUME_STATUSES:
            errors.append(f"{prefix}: invalid volume_measurement_status {status!r}")
        if status == "measured":
            volume = positive_number(
                row["recorded_volume_ml"], f"{prefix} recorded_volume_ml", errors
            )
            if volume is not None:
                volumes.append(volume)
        elif row["recorded_volume_ml"]:
            errors.append(f"{prefix}: volume must be blank when status is {status!r}")
        split = row["split"]
        if split not in SPLITS:
            errors.append(f"{prefix}: invalid split {split!r}")
        if row["split_group_id"] and split:
            group_splits.setdefault(row["split_group_id"], set()).add(split)

    for group, assigned in sorted(group_splits.items()):
        if len(assigned) > 1:
            errors.append(f"split_group_id {group!r} spans splits: {sorted(assigned)}")

    video_ids = [row["video_id"] for row in sessions]
    for video_id in sorted(duplicates(video_ids)):
        errors.append(f"duplicate video_id in sessions: {video_id}")
    known_sessions = {row["collection_session_id"] for row in sessions}
    known_videos = set(video_ids)
    session_by_video = {row["video_id"]: row["collection_session_id"] for row in sessions}
    for berry_id, row in measurement_by_id.items():
        if sessions and row["collection_session_id"] not in known_sessions:
            errors.append(f"{berry_id}: unknown collection_session_id {row['collection_session_id']!r}")
        if sessions and row["video_id"] not in known_videos:
            errors.append(f"{berry_id}: unknown video_id {row['video_id']!r}")
        elif sessions and session_by_video[row["video_id"]] != row["collection_session_id"]:
            errors.append(
                f"{berry_id}: video_id {row['video_id']!r} belongs to session "
                f"{session_by_video[row['video_id']]!r}, not {row['collection_session_id']!r}"
            )

    track_keys: list[str] = []
    matched_berries: set[str] = set()
    for index, row in enumerate(tracks, start=2):
        prefix = f"track mapping row {index}"
        if row["physical_berry_id"] not in measurement_by_id:
            errors.append(f"{prefix}: unknown physical_berry_id {row['physical_berry_id']!r}")
        if not row["video_id"] or not row["track_id"]:
            errors.append(f"{prefix}: video_id and track_id are required")
        key = f"{row['video_id']}::{row['track_id']}"
        track_keys.append(key)
        if row["match_status"] not in MATCH_STATUSES:
            errors.append(f"{prefix}: invalid match_status {row['match_status']!r}")
        if row["match_status"] in {"matched", "partial"}:
            matched_berries.add(row["physical_berry_id"])
    for key in sorted(duplicates(track_keys)):
        errors.append(f"track assigned more than once: {key}")

    split_counts = {
        split: sum(row["split"] == split for row in measurements)
        for split in ("calibration", "dev", "test", "")
    }
    if split_counts[""]:
        warnings.append(f"{split_counts['']} berries do not yet have a frozen split")
    unmatched = set(berry_ids) - matched_berries
    if tracks and unmatched:
        warnings.append(f"{len(unmatched)} berries have no matched or partial tracker fragment")
    if not volumes:
        warnings.append("no measured volumes are available")

    return {
        "schema_version": "field_weight_collection_v1",
        "valid": not errors,
        "physical_berry_count": len(measurements),
        "measured_volume_count": len(volumes),
        "track_fragment_count": len(tracks),
        "matched_physical_berry_count": len(matched_berries),
        "weight_g_min": min(weights) if weights else None,
        "weight_g_max": max(weights) if weights else None,
        "weight_g_mean": mean(weights) if weights else None,
        "volume_ml_min": min(volumes) if volumes else None,
        "volume_ml_max": max(volumes) if volumes else None,
        "volume_ml_mean": mean(volumes) if volumes else None,
        "split_counts": {"unassigned" if key == "" else key: value for key, value in split_counts.items()},
        "errors": errors,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--sessions", type=Path)
    parser.add_argument("--track-mapping", type=Path)
    parser.add_argument("--output-summary", type=Path)
    args = parser.parse_args()

    measurements = read_csv(args.measurements, MEASUREMENT_FIELDS)
    sessions = read_csv(args.sessions, SESSION_FIELDS) if args.sessions else []
    tracks = read_csv(args.track_mapping, TRACK_FIELDS) if args.track_mapping else []
    result = validate(measurements, sessions, tracks)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output_summary:
        args.output_summary.parent.mkdir(parents=True, exist_ok=True)
        args.output_summary.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
