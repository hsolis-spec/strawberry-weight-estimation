"""Summarize tracker outputs when no hand-labeled track IDs are available.

These are proxy stability metrics, not true MOT metrics. The best tracker
should be chosen with visual review and, ideally, a small hand-labeled video
with ground-truth track IDs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def score_tracker_csv(path: Path) -> dict[str, float | int | str]:
    df = pd.read_csv(path)
    if df.empty:
        return {
            "tracker": path.stem.replace("_tracks", ""),
            "num_detections": 0,
            "num_tracks": 0,
            "mean_track_length_frames": 0.0,
            "median_track_length_frames": 0.0,
            "single_frame_track_fraction": 0.0,
            "mean_confidence": 0.0,
        }

    tracker_name = str(df["tracker"].iloc[0]) if "tracker" in df.columns else path.stem.replace("_tracks", "")
    track_lengths = df.groupby("track_id")["frame_index"].nunique()
    confidence = pd.to_numeric(df.get("confidence"), errors="coerce")
    return {
        "tracker": tracker_name,
        "num_detections": int(len(df)),
        "num_tracks": int(df["track_id"].nunique()),
        "mean_track_length_frames": float(track_lengths.mean()),
        "median_track_length_frames": float(track_lengths.median()),
        "max_track_length_frames": int(track_lengths.max()),
        "single_frame_track_fraction": float((track_lengths == 1).mean()),
        "mean_confidence": float(confidence.mean()) if confidence.notna().any() else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score tracker output CSVs with proxy stability metrics.")
    parser.add_argument("--input-root", default="runs/weight_estimation/tracker_comparison")
    parser.add_argument("--output-json", default="runs/weight_estimation/tracker_comparison/tracker_summary.json")
    parser.add_argument("--output-csv", default="runs/weight_estimation/tracker_comparison/tracker_summary.csv")
    args = parser.parse_args()

    input_root = Path(args.input_root)
    csv_paths = sorted(input_root.glob("*_tracks.csv"))
    if not csv_paths:
        raise SystemExit(f"No *_tracks.csv files found under {input_root}")

    scores = [score_tracker_csv(path) for path in csv_paths]
    scores = sorted(
        scores,
        key=lambda row: (
            -float(row["mean_track_length_frames"]),
            float(row["single_frame_track_fraction"]),
            int(row["num_tracks"]),
        ),
    )

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(scores, indent=2), encoding="utf-8")

    output_csv = Path(args.output_csv)
    pd.DataFrame(scores).to_csv(output_csv, index=False)

    print(pd.DataFrame(scores).to_string(index=False))
    print(f"Saved tracker summary to {output_json}")


if __name__ == "__main__":
    main()

