"""Validate the fixed Danone pilot before starting local neural inference."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = PROJECT_ROOT / "reports/danone_weight_pilot_ground_truth_nov22"
INPUT_ROOT = PILOT_ROOT / "model_inputs"
REGISTRY = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_8view_vggt_nov17/candidate_registry.csv"
)
LOCAL_ENV = PROJECT_ROOT / ".venv-weight-dev14-local"
LOCAL_REPOS = PROJECT_ROOT / ".local_weight_dev14/repos"
LOCAL_CACHE = PROJECT_ROOT / ".cache/weight_dev14_local/huggingface/hub"
DEPTH_CHECKPOINT = (
    PROJECT_ROOT
    / "weight_estimation_models/depth_pro_vendor/ml-depth-pro/checkpoints/depth_pro.pt"
)
DEPTH_CHECKPOINT_SHA256 = (
    "3eb35ca68168ad3d14cb150f8947a4edf85589941661fdb2686259c80685c0ce"
)
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video metadata: {path}")
    try:
        return {
            "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
            "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
            "frame_count": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
        }
    finally:
        capture.release()


def assert_close(actual: Any, expected: Any, label: str) -> None:
    if isinstance(expected, float):
        if abs(float(actual) - expected) > 1e-12:
            raise RuntimeError(f"{label}: {actual} != {expected}")
    elif actual != expected:
        raise RuntimeError(f"{label}: {actual!r} != {expected!r}")


def validate_candidates() -> list[dict[str, Any]]:
    frozen = json.loads((PILOT_ROOT / "frozen_candidates.json").read_text())
    if frozen["status"] != "frozen_no_danone_refitting":
        raise RuntimeError("Danone candidate snapshot is not frozen")
    registry = {row["candidate_id"]: row for row in read_csv(REGISTRY)}
    validated: list[dict[str, Any]] = []
    for candidate in frozen["candidates"]:
        candidate_id = candidate["candidate_id"]
        if candidate_id not in registry:
            raise RuntimeError(f"Candidate missing from registry: {candidate_id}")
        row = registry[candidate_id]
        parameters = json.loads(row["parameters_json"])
        assert_close(candidate["family"], row["family"], f"{candidate_id} family")
        assert_close(
            candidate["density_g_per_ml"],
            float(row["density_g_per_ml"]),
            f"{candidate_id} density",
        )
        if candidate_id.startswith("cat1b_"):
            fields = (
                "slice_width_px",
                "depth_statistic",
                "track_aggregation",
                "hidden_thickness_ratio_alpha",
                "depth_multiplier",
                "density_g_per_ml",
            )
            for field in fields:
                assert_close(candidate[field], parameters[field], f"{candidate_id} {field}")
        else:
            assert_close(
                candidate["view_count_per_berry"],
                parameters["view_count_per_berry"],
                f"{candidate_id} view count",
            )
            assert_close(
                candidate["native_volume_column"],
                parameters["native_volume_column"],
                f"{candidate_id} volume column",
            )
            assert_close(
                candidate["calibration_model"],
                parameters["calibration_model"],
                f"{candidate_id} calibration model",
            )
            assert_close(
                candidate["slope"],
                parameters["coefficients"]["slope"],
                f"{candidate_id} slope",
            )
            assert_close(
                candidate["intercept_ml"],
                parameters["coefficients"]["intercept_ml"],
                f"{candidate_id} intercept",
            )
        validated.append(
            {
                "candidate_id": candidate_id,
                "family": candidate["family"],
                "registry_match": True,
            }
        )
    if len(validated) != 4:
        raise RuntimeError(f"Expected four candidates, found {len(validated)}")
    return validated


def run() -> dict[str, Any]:
    pilot = read_csv(PILOT_ROOT / "pilot_sample.csv")
    mapping = read_csv(INPUT_ROOT / "mapping.csv")
    all_rows = read_csv(INPUT_ROOT / "all_ground_truth_tracks.csv")
    selected_rows = read_csv(INPUT_ROOT / "selected_ground_truth_tracks.csv")
    manifest = json.loads((INPUT_ROOT / "input_manifest.json").read_text())

    expected_ids = [f"B{index:02d}" for index in range(1, 11)]
    if [row["pilot_berry_id"] for row in pilot] != expected_ids:
        raise RuntimeError("Pilot order is not B01 through B10")
    if [row["physical_berry_id"] for row in mapping] != expected_ids:
        raise RuntimeError("Mapping order is not B01 through B10")
    if (len(all_rows), len(selected_rows), len(mapping)) != (561, 293, 10):
        raise RuntimeError("Danone observation counts changed")
    if manifest["detector_tracker_outputs_used"] is not False:
        raise RuntimeError("Detector/tracker output was introduced into the pilot")
    if manifest["annotation_policy"] != "original_clean_july30_label_studio_ground_truth_only":
        raise RuntimeError("Danone annotation policy changed")

    all_keys = {row["source_observation_id"] for row in all_rows}
    selected_keys = {row["source_observation_id"] for row in selected_rows}
    if len(all_keys) != 561 or len(selected_keys) != 293 or not selected_keys <= all_keys:
        raise RuntimeError("Selected observations are not a unique subset of all observations")
    if len({(row["video_id"], int(row["frame_index"])) for row in selected_rows}) != 293:
        raise RuntimeError("Selected Danone frames are no longer unique")
    if {row["annotation_source"] for row in all_rows} != {
        "clean_july30_label_studio_ground_truth"
    }:
        raise RuntimeError("Unexpected Danone annotation source")
    if {row["confidence_source"] for row in all_rows} != {
        "uniform_manual_annotation_no_detector_score"
    } or {float(row["confidence"]) for row in all_rows} != {1.0}:
        raise RuntimeError("Manual-box confidence policy changed")

    all_config = json.loads((INPUT_ROOT / "source_config_all_views.json").read_text())
    if len(all_config["sources"]) != 8:
        raise RuntimeError("Expected eight Danone source videos")
    metadata: dict[str, dict[str, Any]] = {}
    rows_by_video: dict[str, list[dict[str, str]]] = {}
    for row in all_rows:
        rows_by_video.setdefault(row["video_id"], []).append(row)
    for source in all_config["sources"]:
        video_id = source["video_id"]
        video_path = (INPUT_ROOT / source["video"]).resolve()
        tracks_path = (INPUT_ROOT / source["tracks_csv"]).resolve()
        if not video_path.is_file() or not tracks_path.is_file():
            raise FileNotFoundError(f"Missing Danone source for {video_id}")
        info = video_metadata(video_path)
        for row in rows_by_video[video_id]:
            x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            if not (0 <= x1 < x2 <= info["width"] and 0 <= y1 < y2 <= info["height"]):
                raise RuntimeError(f"Invalid box in {video_id}: {row['source_observation_id']}")
            if not 0 <= int(row["frame_index"]) < info["frame_count"]:
                raise RuntimeError(f"Invalid frame in {video_id}: {row['frame_index']}")
        metadata[video_id] = {"path": str(video_path), **info}

    if not (LOCAL_ENV / ".gflt-setup-complete").is_file():
        raise RuntimeError("Local neural environment completion marker is missing")
    sam2_repo = LOCAL_REPOS / "sam2-2b90b9f5"
    vggt_repo = LOCAL_REPOS / "vggt-a288dd0f"
    if git_commit(sam2_repo) != SAM2_COMMIT or git_commit(vggt_repo) != VGGT_COMMIT:
        raise RuntimeError("Pinned local repository commit changed")
    if sha256(DEPTH_CHECKPOINT) != DEPTH_CHECKPOINT_SHA256:
        raise RuntimeError("Depth Pro checkpoint checksum changed")
    sam2_snapshots = list((LOCAL_CACHE / "models--facebook--sam2.1-hiera-large/snapshots").glob("*"))
    vggt_snapshots = list((LOCAL_CACHE / "models--facebook--VGGT-1B/snapshots").glob("*"))
    if not sam2_snapshots or not vggt_snapshots:
        raise RuntimeError("A local Hugging Face checkpoint snapshot is missing")

    report = {
        "status": "passed_no_inference_started",
        "source_bucket": "danone",
        "pilot_berry_count": 10,
        "source_video_count": 8,
        "all_ground_truth_observation_count": 561,
        "selected_deterministic_observation_count": 293,
        "selected_unique_frame_count": 293,
        "annotation_source": "clean_july30_label_studio_ground_truth",
        "detector_tracker_outputs_used": False,
        "candidates": validate_candidates(),
        "video_metadata": metadata,
        "local_assets": {
            "environment_marker": str(LOCAL_ENV / ".gflt-setup-complete"),
            "sam2_commit": SAM2_COMMIT,
            "vggt_commit": VGGT_COMMIT,
            "depth_pro_checkpoint_sha256": DEPTH_CHECKPOINT_SHA256,
            "sam2_snapshot_count": len(sam2_snapshots),
            "vggt_snapshot_count": len(vggt_snapshots),
        },
        "next_step": "generate_sam2_masks",
    }
    output = PILOT_ROOT / "LOCAL_STEP1_INPUT_VALIDATION.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {**report, "report": str(output)}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
