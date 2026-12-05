"""Prototype video-to-weight-estimates pipeline.

This orchestrates color-normalized video ingestion, frame extraction, YOLO
detection, and box-based weight estimation. Depth-map generation is
intentionally left as a pluggable step because Depth Anything needs separate
dependencies/model weights.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from estimate_strawberry_weight_from_boxes import estimate_weights
from extract_video_frames import extract_frames_from_video, find_videos, write_manifest
from run_strawberry_detector_on_frames import DEFAULT_WEIGHTS, run_detector
from video_color_preprocessing import prepare_video_for_inference, write_ingestion_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the first weight-estimation prototype pipeline.")
    parser.add_argument("--input", default="datasets/Danaone Data")
    parser.add_argument("--every-n-frames", type=int, default=30)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--calibration-json", default=None)
    parser.add_argument("--run-root", default="runs/weight_estimation")
    parser.add_argument(
        "--skip-color-preprocessing",
        action="store_true",
        help="Bypass automatic HLG-to-Rec.709 conversion. Intended only for controlled debugging.",
    )
    parser.add_argument(
        "--force-color-preprocessing",
        action="store_true",
        help="Regenerate an existing color-normalized working video.",
    )
    args = parser.parse_args()

    run_root = Path(args.run_root)
    frame_root = run_root / "frames"
    detections_csv = run_root / "detections" / "strawberry_detections.csv"
    weights_csv = run_root / "weight_estimates" / "strawberry_weight_estimates.csv"

    videos = find_videos(Path(args.input))
    if not videos:
        raise SystemExit(f"No video files found under {args.input}")

    processing_videos = videos
    if not args.skip_color_preprocessing:
        ingestion_root = run_root / "video_ingestion"
        prepared_videos = [
            prepare_video_for_inference(
                video,
                ingestion_root,
                force=args.force_color_preprocessing,
            )
            for video in videos
        ]
        write_ingestion_index(prepared_videos, ingestion_root / "video_ingestion_index.json")
        processing_videos = [prepared.processing_video for prepared in prepared_videos]

    manifest_rows = []
    for video in processing_videos:
        manifest_rows.extend(
            extract_frames_from_video(
                video_path=video,
                output_root=frame_root,
                every_n_frames=args.every_n_frames,
            )
        )
    write_manifest(manifest_rows, run_root / "frames" / "frame_manifest.csv")

    run_detector(
        source=frame_root,
        weights=Path(args.weights),
        output_csv=detections_csv,
        annotated_dir=run_root / "detections" / "annotated",
    )

    estimate_weights(
        detections_csv=detections_csv,
        output_csv=weights_csv,
        calibration_json=Path(args.calibration_json) if args.calibration_json else None,
    )


if __name__ == "__main__":
    main()
