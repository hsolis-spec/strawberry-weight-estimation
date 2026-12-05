# Weight Estimation Experiment Design

## Research question

How do physical structure, task decomposition, training-data volume, and domain
mismatch affect strawberry weight estimation in a data-starved production
setting?

The primary comparison holds detector, tracker, input frames, split units, and
evaluation metrics constant while changing how much intermediate structure is
specified by hand.

## Shared input and output contract

All three systems consume every usable frame for a physical strawberry track.
They receive HLG-to-SDR color-managed RGB, detector boxes, track IDs, and Depth
Pro metric depth with focal-length metadata. Each system emits one weight in
grams per physical berry. Frame count must not change a berry's contribution to
the loss or evaluation.

## Model A: fixed modular physics pipeline

1. Convert HLG HDR HEVC to the production SDR representation.
2. Detect strawberries and associate boxes over time.
3. Segment visible strawberry pixels using a fixed mask method. The strict
   non-learned condition uses red+contour segmentation with deterministic depth
   consistency checks.
4. Back-project masked metric depth with camera intrinsics into visible 3D
   points.
5. Infer the hidden surface with an explicitly documented shape-completion
   assumption or fuse multiple views when camera poses are reliable.
6. Compute volume from the resulting closed geometry.
7. Convert volume to weight with a fixed density or a prespecified
   low-dimensional density function.
8. Aggregate frame estimates robustly to one physical-berry estimate.

No component is fit to berry weight labels in the strict version. A frozen
general-purpose segmentation network is deterministic at inference, but it is
still learned software; if used, report it as a `fixed pretrained + physics`
ablation rather than the strict non-learned mask condition.

The recommended first volume implementation is mask-driven principal-axis
slicing. Rotate the mask into its principal-axis coordinate system, divide the
berry length into narrow slices, convert each slice's visible width and length
increment to metric units with depth and focal length, and use

`dV_i = (pi / 4) * width_i * thickness_i * dl_i`

with `thickness_i = alpha * width_i`. Summing `dV_i` gives the frame volume.
This follows the observed outline instead of forcing the whole berry into one
ellipsoid. `alpha` is the explicit hidden-thickness assumption. It can be fixed
from literature/geometry for the strict model and estimated from measured
volume for a calibrated deterministic variant.

Use every eligible track frame and aggregate frame volumes with a prespecified
robust statistic such as the median. Report frame dispersion as uncertainty.
Do not select only the visually best frames after seeing their errors.

## Model B: deterministic volume plus learned weight mapping

Use exactly the same masking, depth, shape completion, and volume estimate as
Model A. Replace the fixed density equation with a small regularized regressor
that maps deterministic volume and a restricted set of interpretable track
features to weight. Candidate inputs include volume, dimensions, robust depth
statistics, mask stability, and optional color/texture summaries.

Start with ridge/elastic-net regression and a small random-forest baseline.
Keep this regressor low-capacity. Its purpose is to test whether real density
variation and systematic geometric bias can be corrected without asking a
large network to relearn geometry.

## Model C: end-to-end learned track regressor

Provide RGB crops, Depth Pro maps, detector/mask information as soft channels,
and scale metadata to a frame encoder. Aggregate all frame embeddings with
mean pooling, max pooling, and learned attention, then predict one berry weight.
Do not hard-code foreground membership, volume, or density inside this model.

Run input ablations (`RGB`, `RGB+depth`, `RGB+depth+mask`) so any gain can be
attributed to the added information rather than model size alone.

The `RGB` condition is the strictest image-to-weight test. `RGB+depth` and
`RGB+depth+mask` are still learned weight estimators, but they use increasingly
decomposed pretrained intermediate representations. Keeping all three is useful
because it turns "end to end" into a measured continuum rather than a label.

## What a segmentation mask does and does not solve

A mask removes background from the box and describes the visible silhouette.
It can be trained without volume labels: pixel-level foreground masks are the
relevant supervision. Box-prompted pretrained segmenters such as SAM/SAM 2 can
also be evaluated without task-specific training, and the Dyson annotations
provide strawberry instance masks for validation or fine-tuning.

A mask is not a volume estimate. Monocular depth plus a mask is a 2.5D visible
surface; the berry's hidden back surface remains unknown. Physically valid
volume therefore still requires one of:

- multi-view fusion with camera poses and a closed reconstructed surface;
- a documented symmetry/shape-completion assumption; or
- a learned volume model calibrated against measured volume.

For the fastest first prototype, compare the existing red+contour mask against
a box-prompted frozen SAM 2 image mask on the measured phone videos. SAM 2 does
not require strawberry volume labels or strawberry mask training to run. Its
quality must still be checked on calyxes, touching berries, occlusion, and field
lighting. The official Dyson instance masks can support quantitative mask
evaluation or later fine-tuning; segmentation training needs pixel masks, not
volume labels.

The strict non-learned Model A should retain red+contour+depth masks. The frozen
SAM 2 result should be reported as an additional `fixed pretrained + physics`
ablation so a learned segmenter is not mislabeled as a fully hand-specified
algorithm.

## Data-regime and domain-shift matrix

Evaluate each learned system under the same source conditions:

1. Dyson real measurements only.
2. Danone deterministic pseudo-labels only.
3. Dyson plus Danone pseudo-labels, with source-balanced sampling.
4. The best external pretraining condition plus a defined small local
   calibration subset when enough local berries exist.

For Dyson, group all viewpoints of one physical berry before splitting. For
Danone, group all frames and any known track fragments of one physical berry.
For the measured phone videos, retain the existing mapping where multiple track
IDs refer to the same berry. No image, view, frame, or fragment of a physical
berry may cross a train/development/test boundary.

Dyson uses close-range RealSense RGB-D in a glasshouse; production uses a
moving phone and inferred monocular depth. Store a domain label for every
sample, do not mix berry identities across splits, and report performance by
domain. Danone pseudo-labels share production-like imagery but inherit the
fixed pipeline's errors. These two sources solve different problems and should
not be treated as interchangeable ground truth.

## Evaluation

Evaluate once per physical berry with MAE (grams), median absolute error, RMSE,
mean signed error (bias), and MAPE where appropriate. Also report deterministic
and hybrid volume MAE in milliliters. Use berry-level bootstrap confidence
intervals once the holdout is large enough.

The current 11 measured berries (10 with volume) are sufficient for plumbing
checks and an exploratory nested leave-one-physical-berry-out comparison. They
are not sufficient for model selection plus an unbiased final claim. Treat them
as a local development/calibration set, then reserve a future farm/session as a
locked final test before tuning thresholds, segmentation, thickness, density,
or network checkpoints against it.

Also report PCW@0.10 and PCW@0.20 so results can be compared with the Dyson
paper, but do not replace error-in-grams metrics with thresholded PCW scores.

## Fast implementation sequence after approval

1. Run red+contour+depth and box-prompted SAM 2 masks on the two measured phone
   videos; render overlays and score a small manually reviewed mask subset.
2. Add Depth Pro back-projection and principal-axis slice integration, keeping
   each frame estimate and its diagnostics.
3. Estimate only the thickness ratio on the 10 measured volumes using nested
   leave-one-berry-out calibration; compare against an uncalibrated fixed ratio.
4. Convert volume to weight with a fixed density for Model A, then train the
   small Model B mapping without changing the upstream volume estimates.
5. Run the frozen-encoder track regressor baselines for Model C using Dyson
   real measurements, Danone pseudo-labels, and their balanced combination.
6. Evaluate all variants once per physical berry on the same local splits and,
   when collected, on the locked new-farm test set.

## Interpretation

This is a principled test of inductive bias under limited data:

- Model A has the strongest assumptions and lowest label demand, but errors in
  depth, masking, shape completion, and density accumulate.
- Model B preserves geometric structure while learning a small correction and
  should be the strongest low-data candidate.
- Model C has the weakest assumptions and greatest capacity, but also the
  greatest sample demand and sensitivity to source-domain mismatch.

Training Model C on Model A's pseudo-labels alone tests whether it can imitate
the deterministic teacher efficiently. It does not demonstrate that it has
learned true weight better than the teacher. Independently measured holdout
berries are required for that conclusion.
