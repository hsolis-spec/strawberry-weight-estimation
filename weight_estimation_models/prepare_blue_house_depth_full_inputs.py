"""Create deterministic per-video inputs for the Blue House FarmShare run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION_ROOT = PROJECT_ROOT / "reports/blue_house_weight_pseudo_labels_nov20"
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/blue_house_weight_pseudo_labels_farmshare_nov21/full_inputs"
)

VIDEO_SPECS = {
    "IMG_7134": {
        "relative_video": "reports/blue_house_unmeasured_tracking_2026_10_24/video_ingestion/IMG_7134/IMG_7134_rec709_sdr.m4v",
        "observation_count": 1808,
        "unique_frame_count": 980,
        "track_count": 83,
    },
    "IMG_7135": {
        "relative_video": "reports/blue_house_unmeasured_tracking_2026_10_24/video_ingestion/IMG_7135/IMG_7135_rec709_sdr.m4v",
        "observation_count": 611,
        "unique_frame_count": 417,
        "track_count": 39,
    },
    "PXL_20261024_215855176": {
        "relative_video": "reports/blue_house_unmeasured_tracking_2026_10_24/video_ingestion/PXL_20261024_215855176/PXL_20261024_215855176_rec709_sdr.m4v",
        "observation_count": 1041,
        "unique_frame_count": 475,
        "track_count": 46,
    },
    "PXL_20261024_215947027": {
        "relative_video": "reports/blue_house_unmeasured_tracking_2026_10_24/video_ingestion/PXL_20261024_215947027/PXL_20261024_215947027_rec709_sdr.m4v",
        "observation_count": 975,
        "unique_frame_count": 693,
        "track_count": 51,
    },
}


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


def run(args: argparse.Namespace) -> dict[str, Any]:
    selection_root = args.selection_root.resolve()
    output_root = args.output_root.resolve()
    observations_path = selection_root / "selected_track_observations.csv"
    frames_path = selection_root / "selected_unique_frames.csv"
    config_path = (
        args.config.resolve()
        if args.config is not None
        else selection_root / "frozen_candidate_pipeline_config.json"
    )

    fields, observations = read_csv(observations_path)
    _, frames = read_csv(frames_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if len(observations) != 4435 or len(frames) != 2565:
        raise RuntimeError(
            f"Unexpected global selection counts: {len(observations)} observations, "
            f"{len(frames)} frames"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    videos: list[dict[str, Any]] = []
    for video_id, spec in VIDEO_SPECS.items():
        rows = [row for row in observations if row["video_id"] == video_id]
        row_frames = {int(row["frame_index"]) for row in rows}
        track_ids = {int(row["track_id"]) for row in rows}
        actual = (len(rows), len(row_frames), len(track_ids))
        expected = (
            spec["observation_count"],
            spec["unique_frame_count"],
            spec["track_count"],
        )
        if actual != expected:
            raise RuntimeError(f"{video_id} counts {actual} do not match {expected}")

        video_path = (PROJECT_ROOT / spec["relative_video"]).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        for row in rows:
            row["processing_video"] = str(video_path)

        tracks_path = output_root / f"{video_id}_selected_tracks.csv"
        write_csv(tracks_path, fields, rows)
        videos.append(
            {
                "video_id": video_id,
                "processing_video": str(video_path),
                "tracks_csv": str(tracks_path),
                **{key: value for key, value in spec.items() if key != "relative_video"},
            }
        )

    manifest = {
        "schema_version": 1,
        "candidate_id": config["candidate_id"],
        "candidate_config": str(config_path.resolve()),
        "observation_count": sum(video["observation_count"] for video in videos),
        "unique_frame_count": sum(video["unique_frame_count"] for video in videos),
        "track_count": sum(video["track_count"] for video in videos),
        "videos": videos,
    }
    if (
        manifest["observation_count"],
        manifest["unique_frame_count"],
        manifest["track_count"],
    ) != (4435, 2565, 219):
        raise RuntimeError("Prepared totals do not match the frozen selection")
    manifest_path = output_root / "full_input_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {**manifest, "manifest": str(manifest_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-root", type=Path, default=DEFAULT_SELECTION_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--config",
        type=Path,
        help="Candidate config to record in the generated input manifest.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
