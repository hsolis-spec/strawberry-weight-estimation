"""Geometry primitives for deterministic strawberry slice integration.

The visible strawberry mask is expressed in its principal-axis coordinate
system and divided into narrow slices along its long axis.  Each slice is
treated as an elliptical cross-section.  This module deliberately separates
the measured image/depth coefficient from the two physical assumptions:

    volume_cm3 = unit_alpha_volume_cm3 * hidden_thickness_ratio_alpha
    weight_g = volume_cm3 * density_g_per_cm3

That separation lets calibration change alpha or density without rerunning
Depth Pro.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable, Literal

import numpy as np


DepthStatistic = Literal["median", "mean", "percentile_05", "percentile_95"]
AggregationMethod = Literal["median", "mean", "confidence_weighted_mean"]


@dataclass(frozen=True)
class SliceRecord:
    slice_index: int
    center_major_px: float
    visible_width_px: float
    slice_length_px: float
    depth_m: float
    centimeters_per_pixel: float
    visible_width_cm: float
    slice_length_cm: float
    unit_alpha_cross_section_cm2: float
    unit_alpha_volume_cm3: float
    mask_pixel_count: int
    valid_depth_pixel_count: int


@dataclass(frozen=True)
class SliceIntegrationResult:
    status: str
    unit_alpha_volume_cm3: float | None
    slice_count_total: int
    slice_count_used: int
    mask_pixel_count: int
    valid_depth_pixel_count: int
    valid_depth_fraction: float
    major_axis_length_px: float | None
    maximum_visible_width_px: float | None
    depth_statistic: str
    slice_width_px: float
    focal_length_px: float
    slices: tuple[SliceRecord, ...]

    def to_summary_dict(self) -> dict[str, object]:
        output = asdict(self)
        output.pop("slices")
        return output


def _depth_reducer(name: DepthStatistic):
    if name == "median":
        return np.median
    if name == "mean":
        return np.mean
    if name == "percentile_05":
        return lambda values: np.percentile(values, 5)
    if name == "percentile_95":
        return lambda values: np.percentile(values, 95)
    raise ValueError(f"Unsupported depth statistic: {name}")


def _principal_coordinates(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask > 0)
    if xs.size < 2:
        raise ValueError("At least two foreground pixels are required.")

    points_xy = np.column_stack((xs, ys)).astype(np.float64)
    centered = points_xy - points_xy.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False, bias=True)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major_axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    minor_axis = np.array((-major_axis[1], major_axis[0]), dtype=np.float64)

    # Resolve the arbitrary eigenvector sign so repeated runs serialize the
    # same coordinates and diagnostics.
    dominant = int(np.argmax(np.abs(major_axis)))
    if major_axis[dominant] < 0:
        major_axis = -major_axis
        minor_axis = -minor_axis

    return centered @ major_axis, centered @ minor_axis


def integrate_mask_slices(
    mask: np.ndarray,
    depth_m: np.ndarray,
    focal_length_px: float,
    slice_width_px: float,
    depth_statistic: DepthStatistic,
) -> SliceIntegrationResult:
    """Return the volume coefficient for alpha=1 from one tracked frame.

    ``mask`` and ``depth_m`` must have identical image coordinates.  The
    result is not a final strawberry volume until it is multiplied by the
    chosen hidden-thickness ratio ``alpha``.
    """

    if mask.ndim != 2 or depth_m.ndim != 2:
        raise ValueError("mask and depth_m must both be 2D arrays")
    if mask.shape != depth_m.shape:
        raise ValueError(f"mask/depth shape mismatch: {mask.shape} != {depth_m.shape}")
    if not math.isfinite(focal_length_px) or focal_length_px <= 0:
        raise ValueError("focal_length_px must be finite and greater than zero")
    if not math.isfinite(slice_width_px) or slice_width_px <= 0:
        raise ValueError("slice_width_px must be finite and greater than zero")

    reducer = _depth_reducer(depth_statistic)
    foreground = mask > 0
    mask_pixel_count = int(np.count_nonzero(foreground))
    valid_depth = foreground & np.isfinite(depth_m) & (depth_m > 0)
    valid_depth_pixel_count = int(np.count_nonzero(valid_depth))
    valid_depth_fraction = (
        valid_depth_pixel_count / mask_pixel_count if mask_pixel_count else 0.0
    )

    empty_fields = {
        "unit_alpha_volume_cm3": None,
        "slice_count_total": 0,
        "slice_count_used": 0,
        "mask_pixel_count": mask_pixel_count,
        "valid_depth_pixel_count": valid_depth_pixel_count,
        "valid_depth_fraction": valid_depth_fraction,
        "major_axis_length_px": None,
        "maximum_visible_width_px": None,
        "depth_statistic": depth_statistic,
        "slice_width_px": float(slice_width_px),
        "focal_length_px": float(focal_length_px),
        "slices": (),
    }
    if mask_pixel_count < 2:
        return SliceIntegrationResult(status="insufficient_mask_pixels", **empty_fields)
    if valid_depth_pixel_count == 0:
        return SliceIntegrationResult(status="no_valid_masked_depth", **empty_fields)

    major, minor = _principal_coordinates(mask)
    foreground_depth = depth_m[foreground].astype(np.float64)
    finite_depth = np.isfinite(foreground_depth) & (foreground_depth > 0)

    major_min = math.floor(float(major.min()) / slice_width_px) * slice_width_px
    major_max = math.ceil(float(major.max()) / slice_width_px) * slice_width_px
    span_px = max(slice_width_px, major_max - major_min + slice_width_px)
    slice_count_total = max(1, int(math.ceil(span_px / slice_width_px)))
    slice_ids = np.floor((major - major_min) / slice_width_px).astype(np.int64)
    slice_ids = np.clip(slice_ids, 0, slice_count_total - 1)

    records: list[SliceRecord] = []
    for slice_index in range(slice_count_total):
        in_slice = slice_ids == slice_index
        mask_count = int(np.count_nonzero(in_slice))
        if mask_count == 0:
            continue
        valid_in_slice = in_slice & finite_depth
        valid_count = int(np.count_nonzero(valid_in_slice))
        if valid_count == 0:
            continue

        slice_minor = minor[in_slice]
        # Pixel centers span one pixel less than the occupied raster support;
        # adding one pixel recovers that support width.
        visible_width_px = float(slice_minor.max() - slice_minor.min() + 1.0)
        z_m = float(reducer(foreground_depth[valid_in_slice]))
        centimeters_per_pixel = (z_m / focal_length_px) * 100.0
        visible_width_cm = visible_width_px * centimeters_per_pixel
        slice_length_cm = slice_width_px * centimeters_per_pixel

        # With alpha=1, hidden thickness equals visible width.  Calibration
        # later multiplies the summed coefficient by the selected alpha.
        cross_section_cm2 = (math.pi / 4.0) * visible_width_cm**2
        volume_cm3 = cross_section_cm2 * slice_length_cm
        records.append(
            SliceRecord(
                slice_index=slice_index,
                center_major_px=major_min + (slice_index + 0.5) * slice_width_px,
                visible_width_px=visible_width_px,
                slice_length_px=float(slice_width_px),
                depth_m=z_m,
                centimeters_per_pixel=centimeters_per_pixel,
                visible_width_cm=visible_width_cm,
                slice_length_cm=slice_length_cm,
                unit_alpha_cross_section_cm2=cross_section_cm2,
                unit_alpha_volume_cm3=volume_cm3,
                mask_pixel_count=mask_count,
                valid_depth_pixel_count=valid_count,
            )
        )

    unit_volume = float(sum(record.unit_alpha_volume_cm3 for record in records))
    return SliceIntegrationResult(
        status="ok" if records else "no_usable_slices",
        unit_alpha_volume_cm3=unit_volume if records else None,
        slice_count_total=slice_count_total,
        slice_count_used=len(records),
        mask_pixel_count=mask_pixel_count,
        valid_depth_pixel_count=valid_depth_pixel_count,
        valid_depth_fraction=valid_depth_fraction,
        major_axis_length_px=float(major.max() - major.min() + 1.0),
        maximum_visible_width_px=(
            max(record.visible_width_px for record in records) if records else None
        ),
        depth_statistic=depth_statistic,
        slice_width_px=float(slice_width_px),
        focal_length_px=float(focal_length_px),
        slices=tuple(records),
    )


def apply_physical_parameters(
    unit_alpha_volume_cm3: float | None,
    hidden_thickness_ratio_alpha: float | None,
    density_g_per_cm3: float | None,
) -> dict[str, float | None]:
    """Apply explicit physical assumptions without silently defaulting them."""

    volume_cm3 = None
    weight_g = None
    if unit_alpha_volume_cm3 is not None and hidden_thickness_ratio_alpha is not None:
        if not math.isfinite(hidden_thickness_ratio_alpha) or hidden_thickness_ratio_alpha <= 0:
            raise ValueError("hidden_thickness_ratio_alpha must be greater than zero")
        volume_cm3 = unit_alpha_volume_cm3 * hidden_thickness_ratio_alpha
    if volume_cm3 is not None and density_g_per_cm3 is not None:
        if not math.isfinite(density_g_per_cm3) or density_g_per_cm3 <= 0:
            raise ValueError("density_g_per_cm3 must be greater than zero")
        weight_g = volume_cm3 * density_g_per_cm3
    return {"estimated_volume_cm3": volume_cm3, "estimated_weight_g": weight_g}


def aggregate_values(
    values: Iterable[float],
    method: AggregationMethod,
    confidences: Iterable[float] | None = None,
) -> float:
    numeric = np.asarray(list(values), dtype=np.float64)
    if numeric.size == 0:
        raise ValueError("Cannot aggregate an empty value sequence")
    if method == "median":
        return float(np.median(numeric))
    if method == "mean":
        return float(np.mean(numeric))
    if method == "confidence_weighted_mean":
        if confidences is None:
            raise ValueError("confidences are required for confidence_weighted_mean")
        weights = np.asarray(list(confidences), dtype=np.float64)
        if weights.shape != numeric.shape:
            raise ValueError("values and confidences must have the same length")
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or float(weights.sum()) <= 0:
            raise ValueError("confidences must be finite, nonnegative, and sum above zero")
        return float(np.average(numeric, weights=weights))
    raise ValueError(f"Unsupported aggregation method: {method}")
