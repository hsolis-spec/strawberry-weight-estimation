# Weight Estimation Models

This folder is for the third model layer in the Global Farm Loss Tool prototype:
estimating strawberry size, volume, and approximate weight from field videos.

## Intended Pipeline

1. Video ingestion inspects color metadata. BT.2020 HLG HDR video is converted
   to Rec.709 SDR; ordinary SDR video passes through unchanged.
2. The normalized processing video is sampled into high-quality frames.
3. A depth estimator produces depth maps for each sampled frame. Current options are:
   - Depth Anything-style relative depth plus a reference/calibration step.
   - Apple Depth Pro metric depth in meters.
4. A calibration or validation step checks whether the depth/pixel scale is trustworthy for the farm video.
5. The strawberry detector runs on each frame and returns bounding boxes.
6. A tracker links boxes for the same strawberry across frames and assigns `track_id`.
7. The quality classifier runs on tracked strawberry crops and aggregates predictions by `track_id`.
8. The weight estimator combines each tracked box with calibration/depth metadata and estimates volume and weight.

The current detector can be used with video. The script `track_strawberries_in_video.py` reads a video, runs the existing fine-tuned YOLOv8 model frame by frame, and assigns a persistent `track_id` using an IoU tracker.

## Important Depth Note

Depth Anything-style models usually output relative depth, not true real-world depth in meters. For farm weight estimation, relative depth needs a metric reference. Good options are:

- Known furrow width submitted as metadata.
- A measuring tape, ruler, or calibration object shown at the start of the video.
- Camera metadata plus a structured capture protocol.

Without calibration, this code can report a relative volume index, but not a trustworthy gram estimate.

## Files

- `google_photos_album_downloader.py`: Tries to extract accessible preview/media URLs from the Google Photos `.url` file and save them locally.
- `extract_video_frames.py`: Extracts frames from videos into a frame dataset.
- `run_depth_anything_relative_depth.py`: Runs local Hugging Face Depth Anything-style inference on image folders or directly on a video.
- `run_depth_pro_metric_depth.py`: Runs Apple's Depth Pro model on image folders or directly on a video and saves metric depth maps in meters.
- `run_strawberry_detector_on_frames.py`: Runs the existing fine-tuned YOLOv8 detector on frames or videos.
- `track_strawberries_in_video.py`: Runs YOLOv8 on video frames and links detections into strawberry tracks.
- `run_tracker_comparison.py`: Runs ByteTrack, BoT-SORT, and DeepSORT with the same fine-tuned YOLOv8 detector.
- `score_tracker_outputs.py`: Produces proxy tracker-stability metrics when ground-truth track IDs are not available.
- `depth_metadata_schema.py`: Shared dataclasses/schema helpers for depth and calibration metadata.
- `calibrate_relative_depth.py`: Calibration helpers using known furrow width or reference-object measurements.
- `estimate_strawberry_weight_from_boxes.py`: First-pass ellipsoid volume/weight estimator from bounding boxes and calibration metadata.
- `aggregate_track_weight_estimates.py`: Aggregates per-frame estimates into one row per tracked strawberry.
- `depth_regression_baselines.py`: Classical regression baselines such as linear regression, ridge regression, and linear SVM regression.
- `pipeline_video_to_weight_estimates.py`: Lightweight orchestrator for frame extraction, detection, and weight estimates.
- `video_color_preprocessing.py`: Detects HLG input, converts it to Rec.709 SDR,
  validates frame geometry, and records an ingestion manifest.
- `deterministic_slice_integration.py`: Pure geometry functions for
  principal-axis slice integration and explicit volume/weight parameters.
- `run_deterministic_slice_weight_pipeline.py`: Runs Depth Pro, the selected
  red+contour mask, slice integration, and track aggregation on YOLOv8 +
  BoT-SORT CSV output.
- `deterministic_slice_config.example.json`: Intentionally unresolved
  scientific choices; the pipeline will not silently fill them.
- `SLICE_INTEGRATION_METHOD.md`: Beginner-oriented explanation of the method,
  equations, variables, assumptions, and limitations.
- `DETERMINISTIC_SLICE_DECISIONS.md`: The five scientific choices that remain
  intentionally unresolved before calibration.

The preprocessing decision and pre-production checklist are documented in:

`../VIDEO_COLOR_PREPROCESSING_PRODUCTION_GATE_OCT13.md`

Inspect metadata without converting:

```bash
./.venv/bin/python weight_estimation_models/video_color_preprocessing.py \
  --inspect-only path/to/video.mp4
```

Prepare one or more videos for inference:

```bash
./.venv/bin/python weight_estimation_models/video_color_preprocessing.py \
  path/to/video1.mp4 path/to/video2.mp4 \
  --output-root runs/video_ingestion
```

## Video-First Commands

Run local relative depth on a video:

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 weight_estimation_models/run_depth_anything_relative_depth.py \
  --input "datasets/Danaone Data/raw/example_video.mp4" \
  --every-n-frames 5 \
  --output-dir runs/weight_estimation/depth_maps/example_video
```

Run Apple Depth Pro metric depth on a video:

```bash
weight_estimation_models/depth_pro_env/bin/python \
  weight_estimation_models/run_depth_pro_metric_depth.py \
  --input "datasets/Danaone Data/raw/example_video.mp4" \
  --every-n-frames 5 \
  --output-dir runs/weight_estimation/depth_pro_metric_depth/example_video
```

Depth Pro was installed in an isolated virtual environment:

```text
weight_estimation_models/depth_pro_env/
```

The Apple repository and checkpoint are vendored here:

```text
weight_estimation_models/depth_pro_vendor/ml-depth-pro/
weight_estimation_models/depth_pro_vendor/ml-depth-pro/checkpoints/depth_pro.pt
```

## Depth Anything vs Depth Pro

Depth Anything is useful as a lightweight baseline and often gives clean relative geometry, but its output is not in meters. For strawberry weight estimation, it still needs a known reference such as furrow width, a ruler, or another calibration object before a bounding box can become a real-world size estimate.

Depth Pro is a stronger candidate for the weight-estimation layer because it predicts metric depth in meters and estimates focal length from a single image. That could reduce the burden on farmers because we may not need a calibration object in every video. However, monocular metric depth can still be wrong under domain shift, unusual camera motion, heavy occlusion, close-up macro imagery, or field scenes that differ from its training data. For this project, Depth Pro should be treated as "metric but still needs validation," not automatically ground truth.

The practical comparison should be:

```text
Depth Anything + reference object/furrow width
vs.
Depth Pro raw metric depth
vs.
Depth Pro corrected by a simple reference measurement
```

The last option may be the most robust: use Depth Pro for dense metric depth, then use one farmer-provided known measurement to correct any scale bias in the specific video.

## Multi-view 3D reconstruction prototype

The VGGT, MASt3R-SLAM, and SAM 3D Objects comparison is documented in
[`multiview_reconstruction/README.md`](multiview_reconstruction/README.md).
It consumes the selected detector/tracker output and red-contour masks, emits
standardized geometry artifacts, and keeps native model scale separate from
the measured-berry calibration.

Track strawberries in a video:

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 weight_estimation_models/track_strawberries_in_video.py \
  --video "datasets/Danaone Data/raw/example_video.mp4" \
  --output-csv runs/weight_estimation/tracking/example_video_tracks.csv
```

Compare ByteTrack, BoT-SORT, and DeepSORT:

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 weight_estimation_models/run_tracker_comparison.py \
  --video "datasets/Danaone Data/raw/example_video.mp4" \
  --output-root runs/weight_estimation/tracker_comparison/example_video
```

Summarize tracker stability:

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 weight_estimation_models/score_tracker_outputs.py \
  --input-root runs/weight_estimation/tracker_comparison/example_video
```

Without hand-labeled video track IDs, the summary metrics are proxies: longer tracks, fewer one-frame tracks, and stable detections usually indicate better tracking. The real best choice should be confirmed by visually reviewing the annotated videos and, ideally, labeling a small validation video with ground-truth strawberry IDs.

Run quality predictions on tracked video crops:

```bash
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 quality_models/predict_defects_on_tracked_video_crops.py \
  --video "datasets/Danaone Data/raw/example_video.mp4" \
  --tracks-csv runs/weight_estimation/tracking/example_video_tracks.csv \
  --architecture efficientnet_b0
```

The quality command works with the current crop-based classifiers. No retraining is required to make them run on video crops, but retraining on video-derived crop data would likely improve performance.

## Suggested Folder Layout

```text
datasets/
  Danaone Data/
    raw/                         # original downloaded videos/photos, when available
    google_photos_extracted/      # accessible media pulled from Google Photos page

runs/
  weight_estimation/
    frames/
    detections/
    weight_estimates/
```
