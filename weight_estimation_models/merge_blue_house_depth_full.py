"""Merge and validate all completed Blue House per-video pseudo-label outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


FILES = (
    "per_observation_slice_estimates.csv",
    "per_slice_components.csv",
    "track_estimates_all_aggregations.csv",
    "track_estimates_selected_aggregation.csv",
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_root = args.output_root.resolve()
    input_manifest = json.loads(args.input_manifest.read_text(encoding="utf-8"))
    merged_root = output_root / "merged"
    merged_root.mkdir(parents=True, exist_ok=True)

    checkpoints: list[dict[str, Any]] = []
    merged_counts: dict[str, int] = {}
    for filename in FILES:
        combined: list[dict[str, str]] = []
        expected_fields: list[str] | None = None
        for video in input_manifest["videos"]:
            video_root = output_root / "per_video" / video["video_id"]
            checkpoint_path = video_root / "VIDEO_SUCCESS.json"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Missing video checkpoint: {checkpoint_path}")
            if filename == FILES[0]:
                checkpoints.append(json.loads(checkpoint_path.read_text(encoding="utf-8")))
            fields, rows = read_csv(video_root / filename)
            if expected_fields is None:
                expected_fields = fields
            elif fields != expected_fields:
                raise RuntimeError(f"CSV schema mismatch in {filename}")
            combined.extend(rows)
        write_csv(merged_root / filename, expected_fields or [], combined)
        merged_counts[filename] = len(combined)

    observations = read_csv(merged_root / FILES[0])[1]
    selected = read_csv(merged_root / FILES[3])[1]
    actual = {
        "observation_count": len(observations),
        "unique_frame_count": len(
            {(row["video_id"], int(row["frame_index"])) for row in observations}
        ),
        "track_count": len({(row["video_id"], int(row["track_id"])) for row in selected}),
    }
    expected = {
        "observation_count": input_manifest["observation_count"],
        "unique_frame_count": input_manifest["unique_frame_count"],
        "track_count": input_manifest["track_count"],
    }
    if actual != expected:
        raise RuntimeError(f"Merged counts {actual} do not match {expected}")
    if len(selected) != expected["track_count"]:
        raise RuntimeError("Merged selected output is not one row per track")

    summary = {
        "status": "complete",
        "candidate_id": input_manifest["candidate_id"],
        **actual,
        "usable_observation_count": sum(
            row["slice_integration_status"] == "ok" for row in observations
        ),
        "merged_csv_counts": merged_counts,
        "video_checkpoints": checkpoints,
        "merged_root": str(merged_root),
    }
    (merged_root / "FULL_SUCCESS.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
