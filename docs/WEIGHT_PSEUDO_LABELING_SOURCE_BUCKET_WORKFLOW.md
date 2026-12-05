# Weight Pseudo-Labeling Workflow by Source

Status: frozen working plan as of 2026-11-22.

This document records the source-specific pseudo-labeling plan. It must be
updated when a labeler, source assignment, or aggregation rule changes. Raw
model outputs must always be retained so pseudo-labels can be regenerated.

## Source Buckets

### GoodFarms

GoodFarms is the distribution represented by the original 11 calibration
berries. These berries are already hand measured. Preserve their measured
weights as ground truth; do not replace them with pseudo-labels.

### Blue House

Blue House is the distribution represented by LS001-LS010. The existing
October 24 collection is reserved as measured ground-truth data, not as a
pseudo-label training pool. Its two source passes are:

- `PXL_20261024_211735194.mp4`
- `PXL_20261024_211902699.mp4`

`PXL_20261024_211936188.mp4` is a separate, longer pointing/identity-reference
video of the same row. It is not identical to either source pass, is not the
Label Studio task video, and is excluded from all future workflows. The Label
Studio project used a Rec.709 copy of
`PXL_20261024_211735194.mp4` and added 14 independent manual tracks.

Do not pseudo-label these existing ground-truth videos. Use the frozen Blue
House labeler below on newly uploaded, unmeasured Blue House videos.

The first unmeasured Blue House batch is stored under:

`datasets/strawberry_weight_multisource/pseudo_label_sources/blue_house_2026_10_24/`

It contains four source videos: `IMG_7134.MOV`, `IMG_7135.MOV`,
`PXL_20261024_215855176.mp4`, and `PXL_20261024_215947027.mp4`.

FarmShare job `2003299` completed successfully on 2026-11-22. It applied the
frozen Blue House labeler to 4,435 selected observations spanning 2,565 unique
frames and 219 eligible retained tracks. These outputs remain Blue House-only
and must not be mixed with the Danone model-selection pilot.

The track-level range audit failed: 81 of 219 predictions were within the
expected 0--65 g range, 138 were above 65 g, none were below zero, and the
maximum was 824.55 g. The predictions were not clipped or discarded. The
canonical track-level file is marked `hold_for_labeler_qc` and is not ready for
deep-learning training until the systematic label failure is resolved.

Canonical audit files:

- `datasets/strawberry_weight_multisource/pseudo_labels/blue_house_nov22/track_weight_pseudo_labels.csv`
- `datasets/strawberry_weight_multisource/pseudo_labels/blue_house_nov22/track_weight_pseudo_labels_summary.json`

The complete original job-2003299 output, inputs, workflow code, canonical
export, analysis, and checksums are preserved at:

`reports/blue_house_weight_pseudo_label_history/original_depthscale_pair019_job2003299/`

FarmShare job `2010936` is a separate rerun using the pre-existing frozen
alpha-plus-density candidate
`cat1a_color_alpha_density__sw3_percentile_95_confidence_weighted_mean_pair091`.
Its outputs must be evaluated separately and must not overwrite the historical
job-2003299 snapshot.

Existing detector/tracker artifacts contain 66 raw track IDs for `...5194`
and 48 for `...2699`. These are 114 track fragments, not 114 confirmed unique
physical strawberries. The videos traverse the same row, and tracker
fragmentation, duplicate tracks, or false detections may occur. Keep a durable
observation ID (`video_id` plus `track_id`) and never infer the physical-berry
count from the track count alone.

### Danone

The Danone weight distribution is unknown. The clean July 30 corpus contains
123 hand-labeled ground-truth track sequences. Known fragmented appearances of
the same berries have already been grouped, leaving 120 physical strawberries.
Of these, 93 were considered assessable for visible quality labeling and 27
were not.

Use the original clean hand-labeled ground-truth tracks as the Danone
weight-pseudo-labeling inputs. Do not use YOLOv8n plus BoT-SORT predictions for
this source bucket. A detector/tracker review run created on 2026-11-22 was
explicitly rejected after visual review and is excluded from sampling and
weight inference.

The Danone audit will run exactly four frozen candidates:

- Blue House:
  `cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04`;
- GoodFarms VGGT voxel 96 affine:
  `cat3_vggt_voxel096_affine__density02`;
- GoodFarms VGGT voxel 128 affine:
  `cat3_vggt_voxel128_affine__density04`;
- GoodFarms VGGT voxel 160 affine:
  `cat3_vggt_voxel160_affine__density04`.

`project37_video_01_validation` was the held-out validation video for the
detector-development phase. It remains identified as such in all manifests.
Weight inference may be run on its strawberries, but those outputs must not be
misrepresented as measured ground truth or used to retrain/evaluate the
detector.

Before processing the full ground-truth corpus, draw a reproducible pilot
sample of ten physical berries from the hand-labeled tracks. The pilot uses one
random eligible berry from each of the eight videos plus two additional random
eligible berries, with random seed 20261122. Eligibility requires at least
eight distinct frame observations so the frozen eight-view VGGT workflow is
defined. Run all four frozen models on those same ten berries without
refitting. Compare the 40 predictions in a single chart: ten evenly spaced
berry columns on the x-axis, weight in grams on the y-axis, and one color per
candidate model. A blinded visual comparison is not required. Preserve each
model's prediction separately, check the frequency of predictions below 0 g or
above 65 g, and inspect model disagreement. After the pilot, the user will
select one of the four candidates for the entire Danone ground-truth corpus.
Do not switch labelers berry by berry or video by video, and do not average
model outputs unless this policy is explicitly revised.

## Frozen Blue House Labeler

Primary candidate:

`cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04`

Family: red-contour mask, alpha plus Depth Pro multiplier.

Parameters:

- mask: `red_color_contour_refined_v1`
- slice width: 2 px
- depth statistic: 95th percentile
- track aggregation: median
- hidden-thickness ratio alpha: 1.2322046094877244
- Depth Pro multiplier: 1.5740747641067425
- density: 0.8175193605884467 g/mL

Frozen LS001-LS010 performance:

- mean Huber loss, delta 5 g: 16.471152
- mean absolute error: 5.336178 g
- root mean squared error: 6.621589 g
- mean signed error: +0.031736 g
- prediction range: 2.494079 to 26.514343 g
- predictions outside 0-65 g: 0 of 10

The absolute lowest dev Huber loss was 16.388205 from the alpha-plus-density
family, only 0.082947 lower. That candidate underestimated Blue House berries
by 5.326054 g on average. The selected labeler is therefore the practical dev
winner: almost identical Huber loss with near-zero average signed error.

This selection is provisional because it is based on only ten measured Blue
House berries. Near-zero mean signed error does not establish that individual
errors are random. The selected candidate's dev errors still range from
-8.157159 g to +14.114343 g.

## Output Requirements

Every pseudo-labeled track must retain:

- source bucket and source video;
- detector/tracker track ID and any physical-berry identity mapping;
- model candidate ID and complete parameter record;
- raw predicted weight in grams;
- a below-0-g flag and above-65-g flag;
- the frame policy and mask/depth provenance;
- any model-disagreement value used later;
- whether the row is measured ground truth or a pseudo-label.

Never clip a prediction to 0 or 65 g. Clipping would hide model failure and
create artificial piles at the limits.

## Execution Order

1. **Complete:** compare all 1,000 red-contour candidates and freeze the Blue
   House labeler above.
2. **Complete:** ingest the new unmeasured Blue House videos, run the frozen
   YOLOv8n epoch-12 plus BoT-SORT detector/tracker pipeline, and render review
   videos.
3. **Complete:** manually remove non-strawberry tracks. This is the prototype
   equivalent of the production `is_strawberry` gate.
4. **QC hold:** job `2003299` ran the frozen Blue House labeler on 219 eligible
   retained tracks. The track-level output is packaged, but 138 predictions
   exceeded 65 g. No frame-level table or QA video was generated, and these
   pseudo-labels are not approved for training.
5. **Danone next:** run the four frozen candidates on the reproducible ten-berry
   hand-labeled Danone pilot and produce the specified 40-dot comparison chart.
6. Select one frozen labeler and run it on the complete 120-berry Danone
   ground-truth corpus, with a documented fallback for the four berries having
   fewer than eight distinct frame observations.
7. Build the final pseudo-labeled dataset only after source-specific audit.

## Scientific Interpretation

The working hypothesis is that each source bucket has a reasonably consistent
weight distribution. Treat this as a testable assumption, not a guaranteed
fact. A downstream model will not automatically "learn away" systematic
pseudo-label bias; it can learn and reproduce that bias. Source identity,
model identity, disagreement, and pseudo-label status must therefore remain
available during downstream training and evaluation.
