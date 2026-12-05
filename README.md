# Strawberry Weight Estimation from Tracked Field Video

Research code for estimating strawberry weight from phone video in a
data-limited agricultural setting. The repository contains the weight
pseudo-labeling pipelines and track-level neural regressors used in the Global
Farm Loss Tool class project.

## Scope

The code supports three connected workflows:

1. **Deterministic pseudo-labeling:** red-color/contour segmentation, Apple
   Depth Pro metric depth, principal-axis slice integration, density
   conversion, and track-level aggregation.
2. **Multi-view pseudo-labeling:** SAM 2 masks, VGGT camera/depth/point
   prediction, voxelized surface repair, affine volume calibration, and
   conversion from volume to weight.
3. **Learned track-level regression:** ConvNeXt-Tiny or DINOv2 ViT-S/14 frame
   features aggregated across every frame with mean pooling, max pooling, and
   learned attention before weight regression.

The object detector and tracker are upstream inputs. Weight-estimation scripts
expect a color-managed video and a CSV containing YOLOv8 + BoT-SORT
observations.

## Repository layout

```text
weight_estimation_models/       Core pipelines, training, evaluation, plots
  multiview_reconstruction/     VGGT and surface-reconstruction utilities
detection_models/               Red/contour masking dependency
farmshare/                      Reproducible Slurm experiment scripts
docs/                           Method and cluster workflow notes
examples/                       Synthetic input-schema examples
```

## Data availability

Raw videos, personally collected measurements, Label Studio exports, model
checkpoints, cached embeddings, and generated result archives are deliberately
excluded. They are not required to inspect the implementation. See
[`DATA.md`](DATA.md) and the synthetic CSV files in `examples/` for the input
contracts.

## Installation

Create an environment for the lightweight analysis and regression code:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Apple Depth Pro, SAM 2, and VGGT are external research dependencies and are not
vendored here. Install them from their official repositories and obtain their
checkpoints under their respective licenses:

- Apple Depth Pro: <https://github.com/apple/ml-depth-pro>
- Meta SAM 2: <https://github.com/facebookresearch/sam2>
- Meta VGGT: <https://github.com/facebookresearch/vggt>

## Deterministic pseudo-labeler

The tracked-observation CSV must provide:

```text
frame_index, track_id, confidence, x1, y1, x2, y2
```

Inspect the scientific parameters before inference:

```bash
python weight_estimation_models/run_deterministic_slice_weight_pipeline.py \
  --check-config \
  --config weight_estimation_models/deterministic_slice_config.example.json
```

Run the pipeline after resolving the configuration and external checkpoint
paths:

```bash
python weight_estimation_models/run_deterministic_slice_weight_pipeline.py \
  --video path/to/video_sdr.mp4 \
  --tracks-csv path/to/tracks.csv \
  --config path/to/config.json \
  --checkpoint path/to/depth_pro.pt \
  --output-root runs/deterministic_weight
```

The slice-integration equations and assumptions are described in
[`weight_estimation_models/SLICE_INTEGRATION_METHOD.md`](weight_estimation_models/SLICE_INTEGRATION_METHOD.md).

## SAM 2 + VGGT pseudo-labeler

The multi-view workflow is documented in
[`docs/SAM2_VGGT_PIPELINE_OCT28.md`](docs/SAM2_VGGT_PIPELINE_OCT28.md). In
summary:

1. select ordered views from each tracked berry;
2. generate one strawberry mask per view with SAM 2;
3. infer cameras, depth, and 3D points with VGGT;
4. retain masked strawberry points and reconstruct a surface;
5. repair the surface at fixed voxel resolutions;
6. transform native reconstructed volume using a calibration fit; and
7. aggregate the resulting weight predictions.

All calibration coefficients must be fit on a declared calibration set. Native
VGGT volume is not inherently expressed in milliliters.

## Track-level neural regressors

`weight_track_regression.py` implements the shared track head. Every frame is
encoded by ConvNeXt-Tiny or DINOv2 ViT-S/14, then all frame embeddings are
combined using mean, maximum, and learned-attention pooling. The concatenated
track representation predicts one weight per physical berry.

The experiment scripts support:

- MAE training loss;
- horizontal-flip and deterministic +/-5 degree rotation augmentation;
- AdamW, dropout, weight decay, and gradient clipping;
- composition-weighted ground-truth loss;
- cleaned pseudo-label experiments;
- checkpointing and continuation; and
- locked holdout evaluation.

FarmShare entry points and preflight scripts are under `farmshare/`. The initial
screen is described in
[`docs/FARMSHARE_WEIGHT_REGRESSION_14X3_DEC1.md`](docs/FARMSHARE_WEIGHT_REGRESSION_14X3_DEC1.md).

## Tests

The pure geometry and manifest tests can be run without model checkpoints:

```bash
python -m pytest -q weight_estimation_models/test_deterministic_slice_integration.py
python -m pytest -q weight_estimation_models/test_weight_track_regression.py
```

Tests involving SAM 2, Depth Pro, VGGT, or real videos require the corresponding
external installations and local data.

## Main references

- Liu, Z. et al. (2022). *A ConvNet for the 2020s*. CVPR.
- Oquab, M. et al. (2024). *DINOv2: Learning Robust Visual Features without
  Supervision*. TMLR.
- Wang, J. et al. (2025). *VGGT: Visual Geometry Grounded Transformer*. CVPR.
- Bochkovskii, A. et al. (2024). *Depth Pro: Sharp Monocular Metric Depth in
  Less Than a Second*.
- Ravi, N. et al. (2024). *SAM 2: Segment Anything in Images and Videos*.

See [`CITATION.cff`](CITATION.cff) and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for citation and dependency
details.

## Reproducibility note

This is research code from a small-data prototype. Pseudo-label calibrations
were evaluated on limited ground-truth samples and should not be interpreted as
production-grade agronomic measurements without independent validation.
