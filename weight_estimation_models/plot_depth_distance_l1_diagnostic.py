"""Plot per-berry weight L1 error against recovered Depth Pro distance.

The calibration output retained integrated geometry but not the raw depth maps.
For a saved observation, this script reconstructs the mask-only pixel volume
factor and solves for the constant metric depth that would reproduce the saved
slice-integrated volume. This is a volume-equivalent (cubic-mean) distance, not
the arithmetic mean of all Depth Pro pixels.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.deterministic_slice_integration import (  # noqa: E402
    _principal_coordinates,
)
from weight_estimation_models.run_deterministic_slice_calibration_experiment import (  # noqa: E402
    VIDEO_INPUTS,
    load_selected_track_rows,
    track_to_berry_lookup,
)
from weight_estimation_models.run_deterministic_slice_weight_pipeline import (  # noqa: E402
    mask_for_track_box,
)


DEFAULT_RESULTS = (
    PROJECT_ROOT / "reports/deterministic_slice_calibration_oct21_full_recompute"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)
REFERENCE_SLICE_WIDTH_PX = 1.0
REFERENCE_DEPTH_STATISTIC = "mean"
SAMPLE_SIZE = 100
RANDOM_SEED = 20261023


def pixel_volume_factor(mask: np.ndarray, slice_width_px: float) -> float:
    """Return sum(pi/4 * visible_width_px^2 * slice_length_px)."""

    foreground = mask > 0
    if int(np.count_nonzero(foreground)) < 2:
        return float("nan")
    major, minor = _principal_coordinates(mask)
    major_min = np.floor(float(major.min()) / slice_width_px) * slice_width_px
    major_max = np.ceil(float(major.max()) / slice_width_px) * slice_width_px
    span_px = max(slice_width_px, major_max - major_min + slice_width_px)
    slice_count = max(1, int(np.ceil(span_px / slice_width_px)))
    slice_ids = np.floor((major - major_min) / slice_width_px).astype(np.int64)
    slice_ids = np.clip(slice_ids, 0, slice_count - 1)

    factor = 0.0
    for slice_index in range(slice_count):
        in_slice = slice_ids == slice_index
        if not np.any(in_slice):
            continue
        slice_minor = minor[in_slice]
        visible_width_px = float(slice_minor.max() - slice_minor.min() + 1.0)
        factor += (np.pi / 4.0) * visible_width_px**2 * slice_width_px
    return float(factor)


def reconstruct_pixel_factors() -> pd.DataFrame:
    lookup = track_to_berry_lookup()
    selected = load_selected_track_rows(lookup)
    records: list[dict[str, float | int | str]] = []
    for video_id, paths in VIDEO_INPUTS.items():
        capture = cv2.VideoCapture(str(paths["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {paths['video']}")
        try:
            for frame_index, rows in sorted(selected[video_id].items()):
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read {video_id} frame {frame_index}")
                for row in rows:
                    mask, _ = mask_for_track_box(frame, row)
                    records.append(
                        {
                            "video_id": video_id,
                            "physical_berry_id": row["physical_berry_id"],
                            "track_id": int(row["track_id"]),
                            "frame_index": int(frame_index),
                            "pixel_volume_factor": pixel_volume_factor(
                                mask, REFERENCE_SLICE_WIDTH_PX
                            ),
                        }
                    )
        finally:
            capture.release()
    return pd.DataFrame(records)


def recovered_berry_distances(
    geometry: pd.DataFrame, pixel_factors: pd.DataFrame
) -> pd.DataFrame:
    reference = geometry[
        np.isclose(geometry["slice_width_px"], REFERENCE_SLICE_WIDTH_PX)
        & (geometry["depth_statistic"] == REFERENCE_DEPTH_STATISTIC)
        & (geometry["slice_integration_status"] == "ok")
    ].copy()
    keys = ["video_id", "physical_berry_id", "track_id", "frame_index"]
    reference = reference.merge(pixel_factors, on=keys, how="left", validate="one_to_one")
    if reference["pixel_volume_factor"].isna().any():
        raise RuntimeError("Some geometry observations have no reconstructed pixel factor")

    # V = pixel_factor * (100 * z / focal_px)^3, solved for z in meters.
    reference["volume_equivalent_depth_m"] = (
        reference["focal_length_px"]
        / 100.0
        * np.cbrt(
            reference["unit_alpha_volume_cm3"]
            / reference["pixel_volume_factor"]
        )
    )
    return (
        reference.groupby("physical_berry_id", sort=True)
        .agg(
            mean_volume_equivalent_depth_m=("volume_equivalent_depth_m", "mean"),
            median_volume_equivalent_depth_m=("volume_equivalent_depth_m", "median"),
            minimum_volume_equivalent_depth_m=("volume_equivalent_depth_m", "min"),
            maximum_volume_equivalent_depth_m=("volume_equivalent_depth_m", "max"),
            observation_count=("volume_equivalent_depth_m", "size"),
        )
        .reset_index()
    )


def aggregate_coefficients(rows: pd.DataFrame, method: str) -> pd.Series:
    grouped = rows.groupby("physical_berry_id", sort=True)
    if method == "mean":
        return grouped["unit_alpha_volume_cm3"].mean()
    if method == "median":
        return grouped["unit_alpha_volume_cm3"].median()
    if method == "confidence_weighted_mean":
        return grouped.apply(
            lambda frame: np.average(
                frame["unit_alpha_volume_cm3"], weights=frame["confidence"]
            ),
            include_groups=False,
        )
    raise ValueError(f"Unsupported aggregation: {method}")


def build_trial_points(
    geometry: pd.DataFrame,
    candidates: pd.DataFrame,
    measurements: pd.DataFrame,
    distances: pd.DataFrame,
) -> pd.DataFrame:
    sampled = candidates.sample(n=SAMPLE_SIZE, random_state=RANDOM_SEED).copy()
    truth = measurements.set_index("physical_berry_id")["recorded_weight_g"]
    distance = distances.set_index("physical_berry_id")[
        "mean_volume_equivalent_depth_m"
    ]
    output = []
    for candidate in sampled.itertuples(index=False):
        matching = geometry[
            np.isclose(geometry["slice_width_px"], candidate.slice_width_px)
            & (geometry["depth_statistic"] == candidate.depth_statistic)
            & (geometry["slice_integration_status"] == "ok")
        ]
        coefficient = aggregate_coefficients(matching, candidate.track_aggregation)
        predicted = (
            coefficient
            * float(candidate.hidden_thickness_ratio_alpha)
            * float(candidate.density_g_per_cm3)
        )
        for berry_id in truth.index:
            predicted_weight = float(predicted.loc[berry_id])
            measured_weight = float(truth.loc[berry_id])
            output.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "candidate_rank": int(candidate.rank),
                    "slice_width_px": float(candidate.slice_width_px),
                    "depth_statistic": candidate.depth_statistic,
                    "track_aggregation": candidate.track_aggregation,
                    "hidden_thickness_ratio_alpha": float(
                        candidate.hidden_thickness_ratio_alpha
                    ),
                    "density_g_per_cm3": float(candidate.density_g_per_cm3),
                    "physical_berry_id": berry_id,
                    "mean_volume_equivalent_depth_m": float(distance.loc[berry_id]),
                    "measured_weight_g": measured_weight,
                    "predicted_weight_g": predicted_weight,
                    "weight_l1_error_g": abs(predicted_weight - measured_weight),
                }
            )
    return pd.DataFrame(output)


def plot_trials(points: pd.DataFrame, output: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axis = plt.subplots(figsize=(13.5, 8.5))
    color_map = {
        "mean": "#0072B2",
        "median": "#009E73",
        "percentile_05": "#D55E00",
        "percentile_95": "#CC79A7",
    }
    for _, rows in points.groupby("candidate_id", sort=False):
        rows = rows.sort_values("mean_volume_equivalent_depth_m")
        color = color_map[str(rows["depth_statistic"].iloc[0])]
        axis.plot(
            rows["mean_volume_equivalent_depth_m"],
            rows["weight_l1_error_g"],
            color=color,
            alpha=0.13,
            linewidth=0.85,
            marker="o",
            markersize=2.4,
        )

    for label, color in color_map.items():
        axis.plot([], [], color=color, marker="o", linewidth=1.4, label=label)
    axis.set_title("Weight L1 Error vs. Recovered Depth Pro Distance\n100 Random Calibration Trials; 11 Measured Berries per Trial")
    axis.set_xlabel(
        "Mean volume-equivalent Depth Pro distance from camera (meters)"
    )
    axis.set_ylabel("Absolute weight error, L1 (grams)")
    axis.legend(title="Trial depth statistic", frameon=True, ncol=2)
    axis.text(
        0.01,
        0.01,
        "Distance is recovered from saved slice geometry and is a cubic-mean equivalent, not an arithmetic pixel-depth mean.",
        transform=axis.transAxes,
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    args = parser.parse_args()

    geometry = pd.read_csv(args.results / "per_observation_geometry_variants.csv")
    candidates = pd.read_csv(args.results / "candidate_metrics_ranked.csv")
    measurements = pd.read_csv(args.measurements)
    pixel_factors = reconstruct_pixel_factors()
    distances = recovered_berry_distances(geometry, pixel_factors)
    points = build_trial_points(geometry, candidates, measurements, distances)

    distances.to_csv(
        args.results / "berry_volume_equivalent_depths.csv", index=False
    )
    points.to_csv(
        args.results / "depth_distance_l1_random_100_trials.csv", index=False
    )
    plot_trials(
        points,
        args.results / "depth_distance_vs_weight_l1_random_100_trials.png",
    )
    print(distances.to_string(index=False))


if __name__ == "__main__":
    main()
