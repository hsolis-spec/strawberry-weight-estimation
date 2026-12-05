# Deterministic Slice Integration

## What the method is doing

Slice integration estimates a three-dimensional volume from a two-dimensional
strawberry silhouette by treating the berry as a stack of many thin pieces.
It is the same basic idea used when calculus estimates the volume of a solid
by adding the volumes of many thin cross-sections.

For each tracked video frame:

1. The YOLO box identifies the local search region.
2. The existing red-color plus contour-refined mask identifies visible
   strawberry pixels inside the box.
3. The mask is rotated mathematically into its principal-axis coordinate
   system so the berry's longest direction is the slicing direction.
4. The silhouette is divided into narrow slices along that long direction.
5. Depth Pro depth and focal length convert each slice from pixels to
   centimeters.
6. Each slice is approximated as an elliptical cross-section.
7. The slice volumes are summed.
8. Frame estimates are aggregated to one estimate per BoT-SORT track.
9. Volume is converted to weight with `weight = density * volume`.

The code does not create an averaged image. It measures each frame separately,
then combines the resulting scalar volume estimates at track level.

## The equation

For slice `i`:

```text
dV_i = (pi / 4) * w_i * t_i * dl_i
t_i  = alpha * w_i
V    = sum_i dV_i
W    = rho * V
```

Variables:

- `w_i`: visible strawberry width across slice `i`, in centimeters.
- `t_i`: assumed front-to-back thickness for that slice, in centimeters.
- `dl_i`: slice length along the berry's long axis, in centimeters.
- `alpha`: hidden-thickness ratio. `alpha=1` says front-to-back thickness is
  equal to visible width; `alpha=0.7` says it is 70% of visible width.
- `dV_i`: volume of one thin elliptical slice, in cubic centimeters.
- `V`: estimated frame-level berry volume in cubic centimeters, numerically
  equivalent to milliliters.
- `rho`: strawberry density in grams per cubic centimeter.
- `W`: estimated weight in grams.

The factor `pi/4` is the area formula for an ellipse written using full
diameters rather than radii:

```text
ellipse area = pi * (w_i / 2) * (t_i / 2)
             = (pi / 4) * w_i * t_i
```

Multiplying that area by the thin slice length `dl_i` gives one small volume.
Adding every small volume approximates the volume of the full berry.

## Pixel-to-centimeter conversion

For a point at Depth Pro distance `z_i` and focal length `f_px`:

```text
centimeters_per_pixel_i = 100 * z_i / f_px
w_i  = visible_width_pixels_i * centimeters_per_pixel_i
dl_i = slice_width_pixels * centimeters_per_pixel_i
```

This is the pinhole-camera scale relation. It assumes Depth Pro's metric depth
and focal-length estimate are accurate enough for the frame.

## What is measured and what is assumed

Measured or model-produced:

- tracked box and track ID;
- visible red/contour mask;
- visible width of each slice;
- Depth Pro depth and focal length.

Still assumed or calibrated:

- slice width in pixels;
- whether mean or median masked depth represents each slice;
- whether a robust 5th or 95th percentile represents each slice;
- hidden-thickness ratio `alpha`;
- density `rho`;
- how all frame estimates in a track are aggregated.

The implementation stores `unit_alpha_volume_cm3`, the volume coefficient when
`alpha=1`. Final calculations are therefore explicit:

```text
estimated_volume_cm3 = unit_alpha_volume_cm3 * alpha
estimated_weight_g   = estimated_volume_cm3 * rho
```

No value for `alpha` or `rho` is silently embedded in the coefficient.

## Limitations

- A color mask may omit pale, shaded, specular, or occluded berry regions.
- A single visible silhouette cannot directly measure the hidden back surface.
- Monocular Depth Pro depth can have scale bias or frame-to-frame jitter.
- A camera-facing silhouette changes with viewpoint.
- BoT-SORT fragments can produce more than one track for one physical berry.

The later SAM 2/red-contour plus camera-pose plus point-cloud/TSDF model is the
multi-view comparison. It can fuse different visible surfaces, but still needs
pose-scale alignment, sequence-consistent depth, and conservative completion
where the camera never sees the back of the berry.
