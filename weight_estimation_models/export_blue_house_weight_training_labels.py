"""Export finalized Blue House pseudo-labels for weight-regression training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def project_relative(value: str) -> str:
    path = Path(value)
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return value


def run(args: argparse.Namespace) -> dict[str, Any]:
    selection_root = args.selection_root.resolve()
    prediction_root = args.prediction_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    config_path = selection_root / "frozen_candidate_alpha_density_pair091_pipeline_config.json"
    observations_path = selection_root / "selected_track_observations.csv"
    frames_path = selection_root / "selected_unique_frames.csv"
    predictions_path = prediction_root / "track_estimates_selected_aggregation.csv"
    success_path = prediction_root / "FULL_SUCCESS.json"

    config = json.loads(config_path.read_text(encoding="utf-8"))
    success = json.loads(success_path.read_text(encoding="utf-8"))
    observations = read_csv(observations_path)
    predictions = read_csv(predictions_path)
    candidate_id = config["candidate_id"]

    if success["candidate_id"] != candidate_id:
        raise RuntimeError("Prediction manifest and frozen candidate do not match")
    if len(predictions) != 219 or success["track_count"] != 219:
        raise RuntimeError("Expected exactly 219 finalized Blue House track labels")
    if len(observations) != 4435 or success["observation_count"] != 4435:
        raise RuntimeError("Expected exactly 4,435 Blue House track observations")

    observation_keys = {(row["video_id"], int(row["track_id"])) for row in observations}
    prediction_keys = {(row["video_id"], int(row["track_id"])) for row in predictions}
    if observation_keys != prediction_keys:
        raise RuntimeError("Track keys differ between observations and pseudo-labels")

    processing_videos: dict[str, str] = {}
    for row in observations:
        processing_videos.setdefault(
            row["video_id"], project_relative(row["processing_video"])
        )

    labels: list[dict[str, Any]] = []
    for row in predictions:
        labels.append(
            {
                "source_bucket": "blue_house",
                "video_id": row["video_id"],
                "track_id": int(row["track_id"]),
                "track_label": row["track_label"],
                "pseudo_weight_g": float(row["estimated_weight_g"]),
                "pseudo_volume_ml": float(row["estimated_volume_cm3"]),
                "input_observation_count": int(row["input_observation_count"]),
                "first_frame_index": int(row["first_frame_index"]),
                "last_frame_index": int(row["last_frame_index"]),
                "processing_video": processing_videos[row["video_id"]],
                "candidate_id": candidate_id,
                "mask_method": config["mask_method"],
                "depth_statistic": config["depth_statistic"],
                "track_aggregation": row["aggregation_method"],
                "label_status": "finalized_pseudo_label",
            }
        )
    labels.sort(key=lambda row: (row["video_id"], row["track_id"]))

    labels_output = output_root / "track_weight_labels.csv"
    observations_output = output_root / "track_observations.csv"
    frames_output = output_root / "selected_unique_frames.csv"
    write_csv(labels_output, labels)
    shutil.copy2(observations_path, observations_output)
    shutil.copy2(frames_path, frames_output)

    weights = [float(row["pseudo_weight_g"]) for row in labels]
    manifest = {
        "status": "finalized_for_future_weight_regression_training",
        "source_bucket": "blue_house",
        "candidate_id": candidate_id,
        "track_count": len(labels),
        "observation_count": len(observations),
        "unique_frame_count": success["unique_frame_count"],
        "video_count": len({row["video_id"] for row in labels}),
        "minimum_pseudo_weight_g": min(weights),
        "maximum_pseudo_weight_g": max(weights),
        "mean_pseudo_weight_g": sum(weights) / len(weights),
        "training_split_assigned": False,
        "files": {
            "track_weight_labels": str(labels_output),
            "track_observations": str(observations_output),
            "selected_unique_frames": str(frames_output),
        },
        "source_sha256": {
            "frozen_candidate_config": sha256(config_path),
            "final_track_predictions": sha256(predictions_path),
            "track_observations": sha256(observations_path),
            "full_success_manifest": sha256(success_path),
        },
    }
    manifest_path = output_root / "provenance.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-root", type=Path, required=True)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
