# Video Color Preprocessing and Production Gate

Date: October 13, 2026

## Bookmarked Decision

All model stages must consume the same color-normalized processing video.
Incoming BT.2020 HLG video is converted to Rec.709 SDR before detection,
tracking, quality classification, segmentation, Depth Pro, or weight
estimation. Ordinary Rec.709 SDR video passes through unchanged. The original
upload is always preserved.

The implementation is:

`weight_estimation_models/video_color_preprocessing.py`

The selected YOLOv8n epoch 12 plus BoT-SORT runner and the prototype
video-to-weight pipeline now call this preprocessing step automatically.

## Current Conversion

- Detection: ISO BMFF `nclx` color metadata.
- HLG transfer code: 18.
- Expected HLG primaries and matrix: BT.2020 code 9.
- Converter: Apple AVFoundation `avconvert`.
- Preset: `PresetAppleM4V1080pHD`.
- Required output: Rec.709 primaries, transfer, and matrix code 1.
- Validation: unchanged width, height, frame count, FPS, and duration.
- Auditability: source and processing checksums plus a JSON ingestion manifest.
- PQ HDR transfer code 16 is rejected until a separate path is validated.

## Production Status

**Not approved for production yet.** The automatic workflow is implemented,
but it remains behind this quality gate until the checks below are completed
and recorded.

## Required Quality Gate

- Test representative HLG videos from every supported phone/camera model.
- Test representative ordinary SDR videos and prove they are not converted.
- Compare converted frames against color-managed playback using a color chart
  and real field scenes under sun, shade, and mixed lighting.
- Confirm reds, greens, highlights, and shadows are not clipped or shifted in
  ways that change detector, ripeness, defect, mask, or depth behavior.
- Build hand-labeled new-domain detector and tracker validation sets.
- Compare raw HLG decoding versus normalized SDR using precision, recall,
  mAP, IDF1, MOTA, identity switches, and rendered predictions.
- Verify frame numbers, timestamps, dimensions, and track-to-measurement joins
  remain unchanged after conversion.
- Test repeated conversion attempts and confirm normalized SDR is not converted
  a second time.
- Pin the macOS and conversion implementation used for release, then test for
  unacceptable differences across intended deployment hardware.
- Measure conversion latency, temporary storage, failure recovery, and cleanup.
- Require documented human signoff before removing the
  `requires_preproduction_quality_gate` status from ingestion manifests.

## Operational Rule

If HDR metadata is unsupported, conversion fails, or validation does not pass,
the pipeline must stop. It must not silently run model inference on uncertain
HDR pixels.
