# Decisions Required Before Calibration

The pipeline is implemented, but the example configuration deliberately leaves
five values unset. Fill a copy of `deterministic_slice_config.example.json`
after making the choices below. Do not edit the example into a claim of
calibration; save the resolved file with a calibration-specific name.

## 1. Slice width

Config key: `slice_width_px`

- `1.0`: one-pixel numerical slices; preserves the most silhouette detail but
  follows small contour irregularities.
- `2.0` or `3.0`: wider slices; smooths local contour noise but loses some
  shape detail on small berries.

This changes the numerical discretization of the volume integral.

## 2. Depth statistic

Config key: `depth_statistic`

- `"median"`: less sensitive to a small number of background or bad-depth
  pixels in a slice.
- `"mean"`: uses the full depth distribution but is more sensitive to mask
  leakage and depth outliers.
- `"percentile_05"`: uses a robust near-side depth while ignoring approximately
  the most extreme 5% of unusually near predictions.
- `"percentile_95"`: uses a robust far-side depth while ignoring approximately
  the most extreme 5% of unusually far predictions.

This is calculated independently inside every slice.

## 3. Hidden-thickness ratio

Config key: `hidden_thickness_ratio_alpha`

The camera measures each slice's visible width but not its front-to-back
thickness. The model uses:

```text
thickness_i = alpha * visible_width_i
```

Possible protocols:

- set one fixed geometry value before viewing the local errors;
- estimate one global alpha from the ten berries with measured displacement
  volume, using physical-berry leave-one-out calibration;
- report both as separate strict and calibrated deterministic variants.

Do not tune alpha independently for each frame or berry; that would use the
answer to manufacture the estimate.

## 4. Density

Config key: `density_g_per_cm3`

The deterministic model uses one constant:

```text
weight_g = density_g_per_cm3 * estimated_volume_cm3
```

Possible protocols:

- use a literature value fixed before local evaluation;
- use the mean of the ten measured `weight / displacement_volume` ratios;
- use their median, which is less sensitive to one measurement outlier;
- report literature-fixed and locally calibrated constants as separate
  variants.

Alpha and density cannot be uniquely learned from weights alone because only
their product affects predicted weight. The measured displacement volumes let
us estimate alpha from volume error first and density from measured
weight/volume separately.

## 5. Track aggregation

Config key: `track_aggregation`

- `"median"`: a few poor frames have little influence.
- `"mean"`: every frame contributes equally and extreme frames can shift the
  result.
- `"confidence_weighted_mean"`: higher-YOLO-confidence frames contribute more,
  although detector confidence is not a direct measure of geometric quality.

The pipeline always writes all three aggregation results for comparison. This
setting chooses which one is promoted to the selected output.

## Already fixed by prior project decisions

- input is the color-managed SDR video used by YOLOv8n epoch 12 and BoT-SORT;
- use all raw track observations, including tracks shorter than five frames;
- no box padding;
- foreground method is the previously selected red-color plus contour mask;
- slicing follows the mask's principal long axis;
- no per-frame view-selection heuristic;
- one final estimate is reported per track, with known track fragments mapped
  to physical berry IDs during calibration/evaluation.
