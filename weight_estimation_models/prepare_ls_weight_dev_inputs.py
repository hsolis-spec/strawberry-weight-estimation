"""Prepare the LS001-LS014 manual-track dev set for frozen-model evaluation.

The Label Studio export does not contain detector confidence scores.  This
adapter therefore assigns every manual observation the same neutral confidence
of 1.0.  That preserves every hand-labeled frame and makes the historical
``confidence_weighted_mean`` aggregation reduce to an ordinary mean rather
than inventing confidence values from the dev labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_ROOT = (
    PROJECT_ROOT
    / "label_studio_data/weight_dev_manual_tracks_nov8/identity_audit_nov9"
)
DEFAULT_VIDEO = (
    PROJECT_ROOT
    / "label_studio_data/weight_dev_manual_tracks_nov8/videos"
    / "PXL_20261024_211735194_rec709_sdr_manual_tracking.mp4"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/weight_candidate_dev_evaluation_nov9/inputs"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    audit_root = Path(args.audit_root).resolve()
    video = Path(args.video).resolve()
    output_root = Path(args.output_root).resolve()
    boxes_path = audit_root / "independent_track_boxes_per_frame.csv"
    labels_path = audit_root / "track_weight_quality_label_sheet_user_labeled_main.csv"
    boxes = read_csv(boxes_path)
    labels = [
        row
        for row in read_csv(labels_path)
        if str(row.get("track_label", "")).startswith("LS")
    ]

    expected_labels = [f"LS{index:03d}" for index in range(1, 15)]
    by_label = {row["track_label"]: row for row in labels}
    if sorted(by_label) != expected_labels:
        raise RuntimeError(
            f"Expected exactly {expected_labels}, found {sorted(by_label)}"
        )
    if not video.is_file():
        raise FileNotFoundError(video)

    track_to_label = {int(row["track_id"]): row["track_label"] for row in labels}
    dev_tracks: list[dict[str, Any]] = []
    counts: dict[str, int] = {label: 0 for label in expected_labels}
    for row in boxes:
        track_id = int(row["track_id"])
        track_label = track_to_label.get(track_id)
        if track_label is None:
            continue
        counts[track_label] += 1
        dev_tracks.append(
            {
                "video_id": row["video_id"],
                "frame_index": int(row["frame_index"]),
                "track_id": track_id,
                "track_label": track_label,
                "confidence": 1.0,
                "x1": float(row["x1_px"]),
                "y1": float(row["y1_px"]),
                "x2": float(row["x2_px"]),
                "y2": float(row["y2_px"]),
                "timestamp_seconds": float(row["time_seconds"]),
                "annotation_source": row.get("annotation_source", ""),
                "confidence_source": "uniform_manual_annotation_no_detector_score",
            }
        )
    missing_boxes = [label for label, count in counts.items() if count == 0]
    if missing_boxes:
        raise RuntimeError(f"Manual tracks have no boxes: {missing_boxes}")

    mapping: list[dict[str, Any]] = []
    measurements: list[dict[str, Any]] = []
    for label in expected_labels:
        row = by_label[label]
        weight = float(row["recorded_weight_g"])
        physical_number = int(float(row["physical_berry_id"]))
        mapping.append(
            {
                "physical_berry_id": label,
                "video_id": row["video_id"],
                "track_id": int(row["track_id"]),
                "track_label": label,
                "source_physical_berry_id": physical_number,
                "recorded_weight_g": weight,
                "recorded_volume_ml": "",
                "observation_count": counts[label],
            }
        )
        measurements.append(
            {
                "physical_berry_id": label,
                "source_physical_berry_id": physical_number,
                "recorded_weight_g": weight,
                "recorded_volume_ml": "",
                "source_track_id": int(row["track_id"]),
                "source_video_id": row["video_id"],
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    tracks_output = output_root / "ls_weight_dev_tracks.csv"
    mapping_output = output_root / "ls_weight_dev_mapping.csv"
    measurements_output = output_root / "ls_weight_dev_measurements.csv"
    config_output = output_root / "ls_weight_dev_sources.json"
    write_csv(tracks_output, dev_tracks)
    write_csv(mapping_output, mapping)
    write_csv(measurements_output, measurements)
    config_output.write_text(
        json.dumps(
            {
                "mapping_csv": mapping_output.name,
                "sources": [
                    {
                        "video_id": "PXL_20261024_211735194",
                        "video": os.path.relpath(video, output_root),
                        "tracks_csv": tracks_output.name,
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "evaluation_role": "held_out_development_set_no_candidate_refitting",
        "berry_count": len(measurements),
        "track_observation_count": len(dev_tracks),
        "video": str(video),
        "manual_track_source": str(boxes_path),
        "weight_label_source": str(labels_path),
        "confidence_policy": (
            "uniform 1.0 because Label Studio manual boxes have no detector confidence; "
            "confidence-weighted track aggregation therefore equals the arithmetic mean"
        ),
        "tracks_csv": str(tracks_output),
        "mapping_csv": str(mapping_output),
        "measurements_csv": str(measurements_output),
        "source_config": str(config_output),
        "observations_per_track": counts,
    }
    (output_root / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=DEFAULT_AUDIT_ROOT)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
