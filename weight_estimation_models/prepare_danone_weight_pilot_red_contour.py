"""Stage the frozen Blue House red-contour candidate for the Danone pilot.

The Danone and Blue House source buckets remain separate. This script creates
the generic checkpointed-batch input contract using only the 293 observations
selected for the Danone pilot. Frames are ordered round-robin by pilot berry so
small batches provide coverage across the full 10-berry pilot.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = PROJECT_ROOT / "reports/danone_weight_pilot_ground_truth_nov22"
INPUT_ROOT = PILOT_ROOT / "model_inputs"
SOURCE_CONFIG = INPUT_ROOT / "source_config_selected_32views.json"
CANDIDATE_CONFIG = PILOT_ROOT / "blue_house_candidate_config.json"
OUTPUT_ROOT = PILOT_ROOT / "local_step4_blue_house_red_contour"
EXPECTED_CANDIDATE_ID = (
    "cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04"
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def run() -> dict[str, Any]:
    output_root = OUTPUT_ROOT.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    for name in (
        "selected_track_observations.csv",
        "selected_unique_frames.csv",
        "frozen_candidate_pipeline_config.json",
        "selection_manifest.json",
    ):
        if (output_root / name).exists():
            raise FileExistsError(f"Refusing to overwrite staged input: {output_root / name}")

    candidate = json.loads(CANDIDATE_CONFIG.read_text(encoding="utf-8"))
    if candidate.get("candidate_id") != EXPECTED_CANDIDATE_ID:
        raise RuntimeError("The frozen Blue House candidate ID changed")
    if candidate.get("mask_method") != "red_color_contour_refined_v1":
        raise RuntimeError("The frozen candidate is not the red-contour model")

    source_config = json.loads(SOURCE_CONFIG.read_text(encoding="utf-8"))
    config_root = SOURCE_CONFIG.parent
    observations: list[dict[str, str]] = []
    observation_fields: list[str] | None = None
    video_by_id: dict[str, str] = {}
    for source in source_config["sources"]:
        video_id = str(source["video_id"])
        video = str(resolve(config_root, str(source["video"])))
        tracks = resolve(config_root, str(source["tracks_csv"]))
        fields, rows = read_csv(tracks)
        if observation_fields is None:
            observation_fields = fields
        elif fields != observation_fields:
            raise RuntimeError(f"Track CSV fields differ for {video_id}")
        video_by_id[video_id] = video
        for row in rows:
            staged = dict(row)
            staged["processing_video"] = video
            observations.append(staged)

    if observation_fields is None:
        raise RuntimeError("No Danone pilot observations were found")
    if len(observations) != 293:
        raise RuntimeError(f"Expected 293 selected observations, found {len(observations)}")
    keys = {
        (row["video_id"], int(row["track_id"]), int(row["frame_index"]))
        for row in observations
    }
    if len(keys) != 293:
        raise RuntimeError("Danone selected observations contain duplicate keys")

    by_berry: dict[str, list[dict[str, str]]] = {}
    for row in observations:
        by_berry.setdefault(row["pilot_berry_id"], []).append(row)
    expected_berries = [f"B{index:02d}" for index in range(1, 11)]
    if sorted(by_berry) != expected_berries:
        raise RuntimeError(f"Unexpected pilot berry IDs: {sorted(by_berry)}")
    for rows in by_berry.values():
        rows.sort(key=lambda row: int(row["frame_index"]))

    ordered: list[dict[str, Any]] = []
    for position in range(max(len(rows) for rows in by_berry.values())):
        for berry_id in expected_berries:
            rows = by_berry[berry_id]
            if position >= len(rows):
                continue
            row = rows[position]
            ordered.append(
                {
                    "selection_order": len(ordered),
                    "pilot_berry_id": berry_id,
                    "video_id": row["video_id"],
                    "frame_index": int(row["frame_index"]),
                    "processing_video": video_by_id[row["video_id"]],
                }
            )
    frame_keys = {(row["video_id"], row["frame_index"]) for row in ordered}
    if len(ordered) != 293 or len(frame_keys) != 293:
        raise RuntimeError("Expected 293 unique ordered Depth Pro frames")

    observation_fields = [*observation_fields, "processing_video"]
    write_csv(
        output_root / "selected_track_observations.csv",
        observation_fields,
        observations,
    )
    write_csv(
        output_root / "selected_unique_frames.csv",
        [
            "selection_order",
            "pilot_berry_id",
            "video_id",
            "frame_index",
            "processing_video",
        ],
        ordered,
    )
    (output_root / "frozen_candidate_pipeline_config.json").write_text(
        json.dumps(candidate, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "status": "staged_no_depth_inference_run",
        "source_bucket": "danone",
        "candidate_source_bucket": "blue_house_holdout_dev_selection",
        "candidate_id": EXPECTED_CANDIDATE_ID,
        "source_config": str(SOURCE_CONFIG.resolve()),
        "selected_observation_count": len(observations),
        "selected_unique_frame_count": len(ordered),
        "pilot_berry_count": len(by_berry),
        "frame_ordering": "round_robin_by_pilot_berry_then_frame_index",
        "first_batch_policy": "one selected frame from each of B01-B10",
    }
    (output_root / "selection_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
