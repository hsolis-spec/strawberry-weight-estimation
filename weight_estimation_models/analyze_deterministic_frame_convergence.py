"""Measure deterministic-candidate stability under temporal frame sampling.

The frozen candidates are never refit. Predictions from evenly spaced,
track-fragment-aware subsets are compared with their original all-frame
training predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_REGISTRY = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_8view_vggt_nov17/candidate_registry.csv"
)
DEFAULT_BASELINE = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_8view_vggt_nov17/berry_weight_predictions.csv"
)
DEFAULT_RED_GEOMETRY = (
    PROJECT_ROOT
    / "reports/deterministic_slice_calibration_oct21_full_recompute/per_observation_geometry_variants.csv"
)
DEFAULT_SAM2_GEOMETRY = (
    PROJECT_ROOT
    / "reports/deterministic_slice_sam2_volume_sweep_oct29/geometry/per_observation_geometry_variants.csv"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13/recorded_weight_volume_matches/physical_berry_measurements.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "reports/deterministic_frame_convergence_nov17"

FAMILIES = {
    "red_contour_alpha_density_original_3600": "Red contour: alpha + density",
    "red_contour_alpha_depth_multiplier_top100_huber_x5_density": (
        "Red contour: alpha + depth multiplier"
    ),
    "sam2_alpha_depth_multiplier_top100_huber_x5_density": (
        "SAM2: alpha + depth multiplier"
    ),
}
HUBER_DELTA_G = 5.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def huber_mean(errors: np.ndarray, delta: float = HUBER_DELTA_G) -> float:
    absolute = np.abs(errors)
    losses = np.where(
        absolute <= delta,
        0.5 * np.square(errors),
        delta * (absolute - 0.5 * delta),
    )
    return float(np.mean(losses))


def evenly_spaced_indices(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    if count >= length:
        return list(range(length))
    return sorted(set(int(round(value)) for value in np.linspace(0, length - 1, count)))


def select_track_rows(rows: list[dict[str, str]], max_views: int) -> list[dict[str, str]]:
    """Match the project's deterministic time sampling and fragment coverage."""

    ordered = sorted(rows, key=lambda row: (int(row["frame_index"]), int(row["track_id"])))
    if len(ordered) <= max_views:
        return ordered
    by_track: dict[int, list[dict[str, str]]] = {}
    for row in ordered:
        by_track.setdefault(int(row["track_id"]), []).append(row)
    if len(by_track) > max_views:
        raise ValueError(
            f"Cannot represent {len(by_track)} track fragments with {max_views} views"
        )
    selected_keys = {
        (int(values[len(values) // 2]["frame_index"]), track_id)
        for track_id, values in by_track.items()
    }
    remaining = [
        row
        for row in ordered
        if (int(row["frame_index"]), int(row["track_id"])) not in selected_keys
    ]
    for index in evenly_spaced_indices(len(remaining), max_views - len(selected_keys)):
        row = remaining[index]
        selected_keys.add((int(row["frame_index"]), int(row["track_id"])))
    return [
        row
        for row in ordered
        if (int(row["frame_index"]), int(row["track_id"])) in selected_keys
    ][:max_views]


def sample_geometry(
    rows: list[dict[str, str]], frame_count: int, mask_family: str
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    observation_fields = ("physical_berry_id", "video_id", "track_id", "frame_index")
    unique: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in rows:
        key = tuple(row[field] for field in observation_fields)
        unique.setdefault(key, {field: row[field] for field in observation_fields})
    by_berry: dict[str, list[dict[str, str]]] = {}
    for observation in unique.values():
        by_berry.setdefault(observation["physical_berry_id"], []).append(observation)

    selected_keys: set[tuple[str, str, str, str]] = set()
    manifest_rows: list[dict[str, Any]] = []
    for berry_id, observations in sorted(by_berry.items()):
        selected = select_track_rows(observations, frame_count)
        for row in selected:
            selected_keys.add(tuple(row[field] for field in observation_fields))
        manifest_rows.append(
            {
                "mask_family": mask_family,
                "requested_frames_per_berry": frame_count,
                "physical_berry_id": berry_id,
                "available_observation_count": len(observations),
                "selected_observation_count": len(selected),
                "selected_track_frame_pairs": ";".join(
                    f"{row['track_id']}:{row['frame_index']}" for row in selected
                ),
            }
        )
    sampled = [
        row
        for row in rows
        if tuple(row[field] for field in observation_fields) in selected_keys
    ]
    return sampled, manifest_rows


def aggregate_geometry(
    rows: list[dict[str, str]], slice_widths: tuple[float, ...]
) -> dict[tuple[float, str, str], dict[str, float]]:
    from weight_estimation_models.run_deterministic_slice_depth_scale_experiment import (
        aggregate_geometry as project_aggregate,
    )

    coefficients, _ = project_aggregate(rows, slice_widths=slice_widths)
    return coefficients


def candidate_predictions(
    candidate: dict[str, str],
    red_coefficients: dict[tuple[float, str, str], dict[str, float]],
    sam2_coefficients: dict[tuple[float, str, str], dict[str, float]],
    berry_ids: list[str],
) -> dict[str, float]:
    parameters = json.loads(candidate["parameters_json"])
    family = candidate["family"]
    source = sam2_coefficients if family.startswith("sam2_") else red_coefficients
    variant = (
        float(parameters["slice_width_px"]),
        parameters["depth_statistic"],
        parameters["track_aggregation"],
    )
    if variant not in source:
        raise RuntimeError(f"Missing geometry variant {variant} for {family}")
    coefficients = source[variant]
    missing = sorted(set(berry_ids) - set(coefficients))
    if missing:
        raise RuntimeError(f"Geometry variant {variant} is missing berries: {missing}")
    alpha = float(parameters["hidden_thickness_ratio_alpha"])
    density = float(parameters["density_g_per_ml"])
    depth_multiplier = float(parameters.get("depth_multiplier", 1.0))
    return {
        berry_id: coefficients[berry_id] * alpha * depth_multiplier**3 * density
        for berry_id in berry_ids
    }


def percentile(values: list[float], value: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), value))


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root).resolve()
    registry = [
        row
        for row in read_csv(Path(args.registry).resolve())
        if row["family"] in FAMILIES
    ]
    family_counts = pd.Series([row["family"] for row in registry]).value_counts().to_dict()
    if family_counts != {family: 500 for family in FAMILIES}:
        raise RuntimeError(f"Expected 500 candidates per deterministic family: {family_counts}")

    measurements = {
        row["physical_berry_id"]: float(row["recorded_weight_g"])
        for row in read_csv(Path(args.measurements).resolve())
    }
    berry_ids = sorted(measurements)
    if len(berry_ids) != 11:
        raise RuntimeError(f"Expected 11 training berries, found {len(berry_ids)}")
    truth = np.asarray([measurements[berry_id] for berry_id in berry_ids], dtype=np.float64)

    baseline_rows = read_csv(Path(args.baseline_predictions).resolve())
    candidate_ids = {row["candidate_id"] for row in registry}
    baseline_lookup: dict[str, dict[str, float]] = {}
    for row in baseline_rows:
        if row["candidate_id"] in candidate_ids:
            baseline_lookup.setdefault(row["candidate_id"], {})[
                row["physical_berry_id"]
            ] = float(row["predicted_weight_g"])
    if len(baseline_lookup) != 1500 or any(
        set(values) != set(berry_ids) for values in baseline_lookup.values()
    ):
        raise RuntimeError("Frozen baseline predictions are incomplete")

    red_rows = read_csv(Path(args.red_geometry).resolve())
    sam2_rows = read_csv(Path(args.sam2_geometry).resolve())
    full_red = aggregate_geometry(red_rows, (1.0, 2.0, 3.0))
    full_sam2 = aggregate_geometry(sam2_rows, (3.0,))

    maximum_baseline_difference = 0.0
    baseline_candidate_metrics: dict[str, dict[str, float]] = {}
    for candidate in registry:
        candidate_id = candidate["candidate_id"]
        recomputed = candidate_predictions(candidate, full_red, full_sam2, berry_ids)
        stored = baseline_lookup[candidate_id]
        difference = max(abs(recomputed[key] - stored[key]) for key in berry_ids)
        maximum_baseline_difference = max(maximum_baseline_difference, difference)
        predictions = np.asarray([stored[key] for key in berry_ids], dtype=np.float64)
        errors = predictions - truth
        baseline_candidate_metrics[candidate_id] = {
            "mean_huber_loss": huber_mean(errors),
            "mean_signed_error_g": float(np.mean(errors)),
        }
    if maximum_baseline_difference > 1e-9:
        raise RuntimeError(
            "Recomputed all-frame predictions do not match the frozen baseline: "
            f"max difference={maximum_baseline_difference}"
        )

    candidate_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    for frame_count in args.frame_counts:
        sampled_sam2_rows, shared_selection = sample_geometry(
            sam2_rows, frame_count, "shared_sam2_eligible"
        )
        observation_fields = ("physical_berry_id", "video_id", "track_id", "frame_index")
        shared_keys = {
            tuple(row[field] for field in observation_fields)
            for row in sampled_sam2_rows
        }
        sampled_red_rows = [
            row
            for row in red_rows
            if tuple(row[field] for field in observation_fields) in shared_keys
        ]
        red_keys = {
            tuple(row[field] for field in observation_fields)
            for row in sampled_red_rows
        }
        if red_keys != shared_keys:
            missing = sorted(shared_keys - red_keys)
            raise RuntimeError(f"Red-contour geometry is missing shared frames: {missing}")
        selection_rows.extend(shared_selection)
        sampled_red = aggregate_geometry(sampled_red_rows, (1.0, 2.0, 3.0))
        sampled_sam2 = aggregate_geometry(sampled_sam2_rows, (3.0,))

        for candidate in registry:
            candidate_id = candidate["candidate_id"]
            family = candidate["family"]
            sampled = candidate_predictions(candidate, sampled_red, sampled_sam2, berry_ids)
            baseline = baseline_lookup[candidate_id]
            sampled_values = np.asarray([sampled[key] for key in berry_ids], dtype=np.float64)
            baseline_values = np.asarray([baseline[key] for key in berry_ids], dtype=np.float64)
            deltas = sampled_values - baseline_values
            sampled_errors = sampled_values - truth
            baseline_metrics = baseline_candidate_metrics[candidate_id]
            sampled_huber = huber_mean(sampled_errors)
            sampled_signed = float(np.mean(sampled_errors))
            candidate_rows.append(
                {
                    "frame_count_per_berry": frame_count,
                    "candidate_id": candidate_id,
                    "family": family,
                    "family_label": FAMILIES[family],
                    "mean_absolute_prediction_delta_g": float(np.mean(np.abs(deltas))),
                    "rmse_prediction_delta_g": float(np.sqrt(np.mean(np.square(deltas)))),
                    "maximum_absolute_prediction_delta_g": float(np.max(np.abs(deltas))),
                    "baseline_mean_huber_loss": baseline_metrics["mean_huber_loss"],
                    "sampled_mean_huber_loss": sampled_huber,
                    "signed_huber_loss_change": sampled_huber
                    - baseline_metrics["mean_huber_loss"],
                    "absolute_huber_loss_change": abs(
                        sampled_huber - baseline_metrics["mean_huber_loss"]
                    ),
                    "baseline_mean_signed_error_g": baseline_metrics["mean_signed_error_g"],
                    "sampled_mean_signed_error_g": sampled_signed,
                    "signed_mean_error_change_g": sampled_signed
                    - baseline_metrics["mean_signed_error_g"],
                }
            )
            for berry_id, sampled_value, baseline_value in zip(
                berry_ids, sampled_values, baseline_values
            ):
                prediction_rows.append(
                    {
                        "frame_count_per_berry": frame_count,
                        "candidate_id": candidate_id,
                        "family": family,
                        "physical_berry_id": berry_id,
                        "sampled_prediction_g": float(sampled_value),
                        "all_frame_prediction_g": float(baseline_value),
                        "prediction_delta_g": float(sampled_value - baseline_value),
                    }
                )

    candidate_frame = pd.DataFrame(candidate_rows)
    summary_rows: list[dict[str, Any]] = []
    for frame_count in args.frame_counts:
        for family, label in FAMILIES.items():
            subset = candidate_frame[
                (candidate_frame.frame_count_per_berry == frame_count)
                & (candidate_frame.family == family)
            ].copy()
            baseline_ranks = subset.baseline_mean_huber_loss.rank(method="average")
            sampled_ranks = subset.sampled_mean_huber_loss.rank(method="average")
            spearman = float(baseline_ranks.corr(sampled_ranks))
            baseline_top = set(
                subset.nsmallest(args.top_k, "baseline_mean_huber_loss").candidate_id
            )
            sampled_top = set(
                subset.nsmallest(args.top_k, "sampled_mean_huber_loss").candidate_id
            )
            baseline_best = str(
                subset.nsmallest(1, "baseline_mean_huber_loss").iloc[0].candidate_id
            )
            sampled_best = str(
                subset.nsmallest(1, "sampled_mean_huber_loss").iloc[0].candidate_id
            )
            sample_rank_lookup = {
                candidate_id: int(rank)
                for candidate_id, rank in zip(subset.candidate_id, sampled_ranks)
            }
            prediction_delta = subset.mean_absolute_prediction_delta_g.tolist()
            huber_change = subset.absolute_huber_loss_change.tolist()
            summary_rows.append(
                {
                    "frame_count_per_berry": frame_count,
                    "family": family,
                    "family_label": label,
                    "candidate_count": len(subset),
                    "median_candidate_prediction_mae_vs_all_frames_g": float(
                        np.median(prediction_delta)
                    ),
                    "p95_candidate_prediction_mae_vs_all_frames_g": percentile(
                        prediction_delta, 95
                    ),
                    "maximum_candidate_prediction_mae_vs_all_frames_g": float(
                        np.max(prediction_delta)
                    ),
                    "median_absolute_huber_loss_change": float(np.median(huber_change)),
                    "p95_absolute_huber_loss_change": percentile(huber_change, 95),
                    "huber_ranking_spearman": spearman,
                    f"top_{args.top_k}_candidate_overlap_fraction": len(
                        baseline_top & sampled_top
                    )
                    / args.top_k,
                    "all_frame_best_candidate_id": baseline_best,
                    "sampled_best_candidate_id": sampled_best,
                    "sampled_rank_of_all_frame_best": sample_rank_lookup[baseline_best],
                    "same_best_candidate": baseline_best == sampled_best,
                }
            )

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "convergence_summary_by_family.csv", summary_rows)
    write_csv(output_root / "candidate_convergence_metrics.csv", candidate_rows)
    write_csv(output_root / "berry_prediction_deltas.csv", prediction_rows)
    write_csv(output_root / "selected_training_observations.csv", selection_rows)

    plot_summary(summary_rows, output_root / "convergence_summary.png")
    summary = {
        "analysis_role": "training-cache frame-sampling sensitivity; no refitting",
        "sampling_policy": (
            "one shared, evenly spaced, track-fragment-aware set of SAM2-eligible "
            "frames per berry; the same frames feed red-contour and SAM2 candidates"
        ),
        "frame_counts": args.frame_counts,
        "training_berry_count": len(berry_ids),
        "candidate_count": len(registry),
        "family_count": len(FAMILIES),
        "full_red_contour_observation_count": len(
            {
                (row["physical_berry_id"], row["track_id"], row["frame_index"])
                for row in red_rows
            }
        ),
        "full_sam2_observation_count": len(
            {
                (row["physical_berry_id"], row["track_id"], row["frame_index"])
                for row in sam2_rows
            }
        ),
        "maximum_recomputed_baseline_difference_g": maximum_baseline_difference,
        "top_k": args.top_k,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def plot_summary(rows: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    colors = {
        "red_contour_alpha_density_original_3600": "#D55E00",
        "red_contour_alpha_depth_multiplier_top100_huber_x5_density": "#E69F00",
        "sam2_alpha_depth_multiplier_top100_huber_x5_density": "#009E73",
    }
    frame = pd.DataFrame(rows)
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for family, label in FAMILIES.items():
        subset = frame[frame.family == family].sort_values("frame_count_per_berry")
        axes[0].plot(
            subset.frame_count_per_berry,
            subset.median_candidate_prediction_mae_vs_all_frames_g,
            marker="o",
            linewidth=2,
            color=colors[family],
            label=label,
        )
        axes[1].plot(
            subset.frame_count_per_berry,
            subset.huber_ranking_spearman,
            marker="o",
            linewidth=2,
            color=colors[family],
            label=label,
        )
    axes[0].set_title("Prediction convergence to all-frame baseline")
    axes[0].set_xlabel("Evenly spaced frames per berry")
    axes[0].set_ylabel("Median candidate MAE vs all frames (g)")
    axes[1].set_title("Candidate-ranking stability")
    axes[1].set_xlabel("Evenly spaced frames per berry")
    axes[1].set_ylabel("Spearman correlation of Huber rankings")
    axes[1].set_ylim(-0.05, 1.05)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xticks(sorted(frame.frame_count_per_berry.unique()))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("Deterministic Frame-Sampling Convergence (11 Training Berries)")
    figure.tight_layout(rect=(0, 0.1, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY)
    parser.add_argument("--baseline-predictions", default=DEFAULT_BASELINE)
    parser.add_argument("--red-geometry", default=DEFAULT_RED_GEOMETRY)
    parser.add_argument("--sam2-geometry", default=DEFAULT_SAM2_GEOMETRY)
    parser.add_argument("--measurements", default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT)
    parser.add_argument("--frame-counts", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--top-k", type=int, default=50)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
