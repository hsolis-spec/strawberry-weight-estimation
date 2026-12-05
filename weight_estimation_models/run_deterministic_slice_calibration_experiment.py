"""Calibrate deterministic slice integration on the October measured berries.

This experiment is explicitly in-sample calibration for pseudo-label creation,
not an estimate of generalization. Depth Pro runs once per unique tracked frame.
The resulting scalar geometry coefficients are reused across 36 structural
configurations and 100 paired alpha-density samples per configuration.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.deterministic_slice_integration import (  # noqa: E402
    aggregate_values,
    integrate_mask_slices,
)
from weight_estimation_models.run_depth_pro_on_tracked_strawberry_masks import (  # noqa: E402
    load_depth_pro_model,
    resolve_device,
    run_depth_pro_for_frame,
)
from weight_estimation_models.run_deterministic_slice_weight_pipeline import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    mask_for_track_box,
    sam2_mask_for_track_observation,
)
from weight_estimation_models.sam2_track_masks import (  # noqa: E402
    SAM2_MASK_METHOD,
    Sam2MaskStore,
    mask_metadata_touches_frame_edge,
)


DATA_ROOT = PROJECT_ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
MAPPING_CSV = DATA_ROOT / "recorded_weight_volume_matches/track_to_measurement_mapping.csv"
MEASUREMENTS_CSV = DATA_ROOT / "recorded_weight_volume_matches/physical_berry_measurements.csv"
VIDEO_INPUTS = {
    "PXL_20261002_233318021": {
        "video": DATA_ROOT
        / "PXL_20261002_233318021/PXL_20261002_233318021_HLG_to_SDR.m4v",
        "tracks": DATA_ROOT / "PXL_20261002_233318021/raw_botsort_tracked_boxes.csv",
    },
    "PXL_20261002_234559551": {
        "video": DATA_ROOT
        / "PXL_20261002_234559551/PXL_20261002_234559551_HLG_to_SDR.m4v",
        "tracks": DATA_ROOT / "PXL_20261002_234559551/raw_botsort_tracked_boxes.csv",
    },
}
SLICE_WIDTHS = (1.0, 2.0, 3.0)
DEPTH_STATISTICS = ("mean", "median", "percentile_05", "percentile_95")
TRACK_AGGREGATIONS = ("mean", "median", "confidence_weighted_mean")
GEOMETRY_FIELDS = [
    "mask_method",
    "video_id",
    "physical_berry_id",
    "track_id",
    "track_label",
    "frame_index",
    "timestamp_seconds",
    "confidence",
    "slice_width_px",
    "depth_statistic",
    "slice_integration_status",
    "unit_alpha_volume_cm3",
    "slice_count_total",
    "slice_count_used",
    "mask_pixel_count",
    "valid_depth_pixel_count",
    "valid_depth_fraction",
    "major_axis_length_px",
    "maximum_visible_width_px",
    "focal_length_px",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def track_to_berry_lookup() -> dict[tuple[str, int], str]:
    lookup: dict[tuple[str, int], str] = {}
    for row in read_csv(MAPPING_CSV):
        key = (row["video_id"], int(row["track_id"]))
        if key in lookup and lookup[key] != row["physical_berry_id"]:
            raise ValueError(f"Conflicting physical berry mapping for {key}")
        lookup[key] = row["physical_berry_id"]
    return lookup


def load_selected_track_rows(
    lookup: dict[tuple[str, int], str],
) -> dict[str, dict[int, list[dict[str, str]]]]:
    selected: dict[str, dict[int, list[dict[str, str]]]] = {}
    for video_id, paths in VIDEO_INPUTS.items():
        by_frame: dict[int, list[dict[str, str]]] = {}
        for row in read_csv(paths["tracks"]):
            key = (video_id, int(row["track_id"]))
            if key not in lookup:
                continue
            row["physical_berry_id"] = lookup[key]
            by_frame.setdefault(int(row["frame_index"]), []).append(row)
        selected[video_id] = by_frame
    return selected


def completed_geometry_frames(
    geometry_path: Path,
    selected: dict[str, dict[int, list[dict[str, str]]]],
    expected_mask_method: str,
    slice_widths: tuple[float, ...],
    depth_statistics: tuple[str, ...],
) -> set[tuple[str, int]]:
    if not geometry_path.exists() or geometry_path.stat().st_size == 0:
        return set()
    existing_rows = read_csv(geometry_path)
    actual: dict[tuple[str, int], int] = {}
    for row in existing_rows:
        if row.get("mask_method") != expected_mask_method:
            continue
        key = (row["video_id"], int(row["frame_index"]))
        actual[key] = actual.get(key, 0) + 1
    variant_count = len(slice_widths) * len(depth_statistics)
    complete = set()
    for video_id, by_frame in selected.items():
        for frame_index, rows in by_frame.items():
            expected = len(rows) * variant_count
            if actual.get((video_id, frame_index), 0) == expected:
                complete.add((video_id, frame_index))
    retained = [
        row
        for row in existing_rows
        if row.get("mask_method") == expected_mask_method
        and (row["video_id"], int(row["frame_index"])) in complete
    ]
    if len(retained) != len(existing_rows):
        print(
            f"Discarding {len(existing_rows) - len(retained)} partial geometry rows "
            "before resume",
            flush=True,
        )
        if retained:
            write_csv(geometry_path, retained)
        else:
            geometry_path.write_text("", encoding="utf-8")
    return complete


def extract_geometry(
    output_root: Path,
    checkpoint: Path,
    device_name: str,
    mask_manifest: Path | None,
    reject_frame_edge_clipped: bool,
    frame_edge_margin_px: int,
    slice_widths: tuple[float, ...],
    depth_statistics: tuple[str, ...],
) -> dict[str, Any]:
    geometry_path = output_root / "per_observation_geometry_variants.csv"
    lookup = track_to_berry_lookup()
    selected = load_selected_track_rows(lookup)
    mask_store = Sam2MaskStore(mask_manifest) if mask_manifest else None
    mask_method = SAM2_MASK_METHOD if mask_store else "red_color_contour_refined_v1"
    rejected_edge_observations = 0
    if mask_store and reject_frame_edge_clipped:
        for video_id, by_frame in selected.items():
            capture = cv2.VideoCapture(str(VIDEO_INPUTS[video_id]["video"]))
            if not capture.isOpened():
                raise RuntimeError(f"Could not open {VIDEO_INPUTS[video_id]['video']}")
            frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            capture.release()
            filtered: dict[int, list[dict[str, str]]] = {}
            for frame_index, rows in by_frame.items():
                retained: list[dict[str, str]] = []
                for row in rows:
                    observation = mask_store.observation(
                        video_id, int(row["track_id"]), frame_index
                    )
                    if mask_metadata_touches_frame_edge(
                        observation.metadata,
                        frame_width,
                        frame_height,
                        frame_edge_margin_px,
                    ):
                        rejected_edge_observations += 1
                    else:
                        retained.append(row)
                if retained:
                    filtered[frame_index] = retained
            selected[video_id] = filtered
    all_selected_rows = [
        row
        for by_frame in selected.values()
        for rows in by_frame.values()
        for row in rows
    ]
    if mask_store:
        mask_store.validate_coverage(all_selected_rows)
    complete = completed_geometry_frames(
        geometry_path,
        selected,
        mask_method,
        slice_widths,
        depth_statistics,
    )
    pending_count = sum(
        (video_id, frame_index) not in complete
        for video_id, by_frame in selected.items()
        for frame_index in by_frame
    )
    print(
        f"Geometry cache: {len(complete)} complete frames; {pending_count} pending frames",
        flush=True,
    )
    if pending_count == 0:
        return {
            "geometry_path": str(geometry_path),
            "processed_frames": 0,
            "cached_frames": len(complete),
            "rejected_frame_edge_observations": rejected_edge_observations,
            "slice_widths_px": list(slice_widths),
            "depth_statistics": list(depth_statistics),
        }

    output_root.mkdir(parents=True, exist_ok=True)
    needs_header = not geometry_path.exists() or geometry_path.stat().st_size == 0
    output_file = geometry_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(output_file, fieldnames=GEOMETRY_FIELDS)
    if needs_header:
        writer.writeheader()
        output_file.flush()

    device = resolve_device(device_name)
    print(f"Loading Depth Pro on {device}", flush=True)
    model, transform = load_depth_pro_model(checkpoint, device)
    processed_frames = 0
    try:
        for video_id, paths in VIDEO_INPUTS.items():
            by_frame = selected[video_id]
            pending = [
                frame_index
                for frame_index in sorted(by_frame)
                if (video_id, frame_index) not in complete
            ]
            if not pending:
                continue
            capture = cv2.VideoCapture(str(paths["video"]))
            if not capture.isOpened():
                raise RuntimeError(f"Could not open {paths['video']}")
            try:
                for local_index, frame_index in enumerate(pending, start=1):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not read {video_id} frame {frame_index}")
                    depth_m, focal_length_px = run_depth_pro_for_frame(frame, model, transform)
                    if depth_m.shape != frame.shape[:2]:
                        raise RuntimeError(
                            f"Depth/frame shape mismatch at {video_id} frame {frame_index}: "
                            f"{depth_m.shape} != {frame.shape[:2]}"
                        )
                    if focal_length_px is None:
                        raise RuntimeError(
                            f"Depth Pro returned no focal length at {video_id} frame {frame_index}"
                        )

                    for track_row in by_frame[frame_index]:
                        if mask_store:
                            mask, (left, top, right, bottom), _ = (
                                sam2_mask_for_track_observation(
                                    frame.shape[:2], track_row, mask_store
                                )
                            )
                        else:
                            mask, (left, top, right, bottom) = mask_for_track_box(
                                frame, track_row
                            )
                        depth_crop = depth_m[top:bottom, left:right]
                        if mask.shape != depth_crop.shape:
                            raise RuntimeError(
                                f"Mask/depth mismatch at {video_id} frame {frame_index}, "
                                f"track {track_row['track_id']}"
                            )
                        for slice_width in slice_widths:
                            for depth_statistic in depth_statistics:
                                result = integrate_mask_slices(
                                    mask,
                                    depth_crop,
                                    float(focal_length_px),
                                    slice_width,
                                    depth_statistic,
                                )
                                summary = result.to_summary_dict()
                                writer.writerow(
                                    {
                                        "mask_method": mask_method,
                                        "video_id": video_id,
                                        "physical_berry_id": track_row["physical_berry_id"],
                                        "track_id": int(track_row["track_id"]),
                                        "track_label": track_row.get("track_label", ""),
                                        "frame_index": frame_index,
                                        "timestamp_seconds": track_row.get(
                                            "timestamp_seconds", ""
                                        ),
                                        "confidence": float(track_row["confidence"]),
                                        "slice_width_px": slice_width,
                                        "depth_statistic": depth_statistic,
                                        "slice_integration_status": result.status,
                                        "unit_alpha_volume_cm3": (
                                            ""
                                            if result.unit_alpha_volume_cm3 is None
                                            else result.unit_alpha_volume_cm3
                                        ),
                                        "slice_count_total": summary["slice_count_total"],
                                        "slice_count_used": summary["slice_count_used"],
                                        "mask_pixel_count": summary["mask_pixel_count"],
                                        "valid_depth_pixel_count": summary[
                                            "valid_depth_pixel_count"
                                        ],
                                        "valid_depth_fraction": summary[
                                            "valid_depth_fraction"
                                        ],
                                        "major_axis_length_px": summary[
                                            "major_axis_length_px"
                                        ],
                                        "maximum_visible_width_px": summary[
                                            "maximum_visible_width_px"
                                        ],
                                        "focal_length_px": float(focal_length_px),
                                    }
                                )
                    output_file.flush()
                    processed_frames += 1
                    if local_index == 1 or local_index % 10 == 0 or local_index == len(pending):
                        print(
                            f"{video_id}: processed {local_index}/{len(pending)} pending "
                            f"frames (frame {frame_index})",
                            flush=True,
                        )
            finally:
                capture.release()
    finally:
        output_file.close()

    return {
        "geometry_path": str(geometry_path),
        "processed_frames": processed_frames,
        "cached_frames": len(complete),
        "rejected_frame_edge_observations": rejected_edge_observations,
        "slice_widths_px": list(slice_widths),
        "depth_statistics": list(depth_statistics),
    }


def sampled_parameter_pairs(
    count: int,
    seed: int,
    alpha_min: float,
    alpha_max: float,
    density_mean: float,
    density_std: float,
) -> list[dict[str, float | int]]:
    rng = np.random.default_rng(seed)
    alphas = rng.uniform(alpha_min, alpha_max, count)
    densities = rng.normal(density_mean, density_std, count)
    while np.any(densities <= 0):
        invalid = densities <= 0
        densities[invalid] = rng.normal(density_mean, density_std, int(invalid.sum()))
    return [
        {
            "parameter_pair_id": index,
            "hidden_thickness_ratio_alpha": float(alpha),
            "density_g_per_cm3": float(density),
        }
        for index, (alpha, density) in enumerate(zip(alphas, densities), start=1)
    ]


def error_metrics(predicted: np.ndarray, observed: np.ndarray, prefix: str) -> dict[str, float]:
    errors = predicted - observed
    absolute = np.abs(errors)
    return {
        f"{prefix}_mae": float(np.mean(absolute)),
        f"{prefix}_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        f"{prefix}_mape": float(np.mean(absolute / observed)),
        f"{prefix}_bias": float(np.mean(errors)),
        f"{prefix}_max_absolute_error": float(np.max(absolute)),
    }


def calibrate(
    output_root: Path,
    pairs: list[dict[str, float | int]],
) -> dict[str, Any]:
    geometry_rows = read_csv(output_root / "per_observation_geometry_variants.csv")
    mask_methods = {row.get("mask_method", "") for row in geometry_rows}
    mask_methods.discard("")
    if len(mask_methods) > 1:
        raise RuntimeError(f"Geometry cache mixes mask methods: {sorted(mask_methods)}")
    mask_method = next(iter(mask_methods), "historical_unspecified")
    measurements = {
        row["physical_berry_id"]: {
            "weight_g": float(row["recorded_weight_g"]),
            "volume_ml": (
                None if not row["recorded_volume_ml"] else float(row["recorded_volume_ml"])
            ),
        }
        for row in read_csv(MEASUREMENTS_CSV)
    }

    by_variant_berry: dict[tuple[float, str, str], dict[str, list[dict[str, str]]]] = {}
    usable_rows = [
        row
        for row in geometry_rows
        if row["slice_integration_status"] == "ok" and row["unit_alpha_volume_cm3"]
    ]
    for slice_width in SLICE_WIDTHS:
        for depth_statistic in DEPTH_STATISTICS:
            matching = [
                row
                for row in usable_rows
                if math.isclose(float(row["slice_width_px"]), slice_width)
                and row["depth_statistic"] == depth_statistic
            ]
            for aggregation in TRACK_AGGREGATIONS:
                key = (slice_width, depth_statistic, aggregation)
                berry_rows: dict[str, list[dict[str, str]]] = {}
                for row in matching:
                    berry_rows.setdefault(row["physical_berry_id"], []).append(row)
                by_variant_berry[key] = berry_rows

    candidate_rows: list[dict[str, Any]] = []
    coefficients_by_variant: dict[tuple[float, str, str], dict[str, float]] = {}
    for variant, berry_rows in by_variant_berry.items():
        slice_width, depth_statistic, aggregation = variant
        coefficients: dict[str, float] = {}
        observations_per_berry: dict[str, int] = {}
        for berry_id, rows in berry_rows.items():
            values = [float(row["unit_alpha_volume_cm3"]) for row in rows]
            confidences = [float(row["confidence"]) for row in rows]
            coefficients[berry_id] = aggregate_values(values, aggregation, confidences)
            observations_per_berry[berry_id] = len(rows)
        coefficients_by_variant[variant] = coefficients

        volume_ids = [
            berry_id
            for berry_id, truth in measurements.items()
            if truth["volume_ml"] is not None and berry_id in coefficients
        ]
        weight_ids = [berry_id for berry_id in measurements if berry_id in coefficients]
        if len(volume_ids) != 10 or len(weight_ids) != 11:
            raise RuntimeError(
                f"Incomplete berry coverage for {variant}: "
                f"volume={len(volume_ids)}, weight={len(weight_ids)}"
            )

        volume_coefficients = np.asarray([coefficients[x] for x in volume_ids])
        volume_truth = np.asarray([float(measurements[x]["volume_ml"]) for x in volume_ids])
        weight_coefficients = np.asarray([coefficients[x] for x in weight_ids])
        weight_truth = np.asarray([float(measurements[x]["weight_g"]) for x in weight_ids])
        for pair in pairs:
            alpha = float(pair["hidden_thickness_ratio_alpha"])
            density = float(pair["density_g_per_cm3"])
            predicted_volume = volume_coefficients * alpha
            predicted_weight = weight_coefficients * alpha * density
            volume_metrics = error_metrics(predicted_volume, volume_truth, "volume_ml")
            weight_metrics = error_metrics(predicted_weight, weight_truth, "weight_g")
            combined_loss = 0.5 * volume_metrics["volume_ml_mape"] + 0.5 * weight_metrics[
                "weight_g_mape"
            ]
            candidate_rows.append(
                {
                    "candidate_id": (
                        f"sw{int(slice_width)}_{depth_statistic}_{aggregation}_"
                        f"pair{int(pair['parameter_pair_id']):03d}"
                    ),
                    "slice_width_px": slice_width,
                    "depth_statistic": depth_statistic,
                    "track_aggregation": aggregation,
                    **pair,
                    "combined_equal_weight_mape_loss": combined_loss,
                    "volume_berry_count": len(volume_ids),
                    "weight_berry_count": len(weight_ids),
                    "minimum_observations_per_berry": min(observations_per_berry.values()),
                    **volume_metrics,
                    **weight_metrics,
                }
            )

    ranked = sorted(candidate_rows, key=lambda row: row["combined_equal_weight_mape_loss"])
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    best = ranked[0]
    best_variant = (
        float(best["slice_width_px"]),
        str(best["depth_statistic"]),
        str(best["track_aggregation"]),
    )
    best_coefficients = coefficients_by_variant[best_variant]
    best_predictions = []
    for berry_id, truth in measurements.items():
        coefficient = best_coefficients[berry_id]
        volume = coefficient * float(best["hidden_thickness_ratio_alpha"])
        weight = volume * float(best["density_g_per_cm3"])
        best_predictions.append(
            {
                "physical_berry_id": berry_id,
                "measured_volume_ml": truth["volume_ml"],
                "predicted_volume_ml": volume,
                "volume_error_ml": (
                    None if truth["volume_ml"] is None else volume - float(truth["volume_ml"])
                ),
                "measured_weight_g": truth["weight_g"],
                "predicted_weight_g": weight,
                "weight_error_g": weight - float(truth["weight_g"]),
                "unit_alpha_volume_cm3": coefficient,
            }
        )

    write_csv(output_root / "random_alpha_density_pairs.csv", pairs)
    write_csv(output_root / "candidate_metrics_ranked.csv", ranked)
    write_csv(output_root / "best_candidate_per_berry.csv", best_predictions)
    best_config = {
        "schema_version": 1,
        "mask_method": mask_method,
        "slice_axis": "principal_major_axis",
        "slice_width_px": best["slice_width_px"],
        "depth_statistic": best["depth_statistic"],
        "hidden_thickness_model": "alpha_times_visible_width",
        "hidden_thickness_ratio_alpha": best["hidden_thickness_ratio_alpha"],
        "density_model": "constant",
        "density_g_per_cm3": best["density_g_per_cm3"],
        "track_aggregation": best["track_aggregation"],
        "calibration_scope": "in_sample_oct2026_10_volumes_11_weights",
    }
    (output_root / "best_calibrated_config.json").write_text(
        json.dumps(best_config, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "candidate_count": len(ranked),
        "structural_configuration_count": 36,
        "parameter_pair_count_per_structure": len(pairs),
        "best_candidate": best,
        "best_config": best_config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "reports/deterministic_slice_calibration_oct21"),
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument(
        "--mask-manifest",
        help=(
            "SAM2 mask manifest. New deterministic runs should provide this; omitting it "
            "retains the historical red-contour path only for reproducibility."
        ),
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--parameter-pairs", type=int, default=100)
    parser.add_argument("--alpha-min", type=float, default=0.5)
    parser.add_argument("--alpha-max", type=float, default=1.5)
    parser.add_argument("--density-mean", type=float, default=0.9334)
    parser.add_argument("--density-std", type=float, default=0.05)
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Recompute/cache geometry and stop before the historical alpha-density search.",
    )
    parser.add_argument(
        "--recompute-geometry",
        action="store_true",
        help="Discard the geometry cache and rerun Depth Pro on every selected frame.",
    )
    parser.add_argument(
        "--reject-frame-edge-clipped",
        action="store_true",
        help="Exclude SAM2 observations whose foreground touches the image boundary.",
    )
    parser.add_argument("--frame-edge-margin-px", type=int, default=0)
    parser.add_argument(
        "--slice-width-px",
        type=float,
        action="append",
        help="Slice width to extract; repeat for multiple values. Defaults to 1, 2, and 3.",
    )
    parser.add_argument(
        "--depth-statistic",
        action="append",
        choices=DEPTH_STATISTICS,
        help="Depth reducer to extract; repeat for multiple values. Defaults to all four.",
    )
    args = parser.parse_args()
    if args.calibrate_only and args.extract_only:
        parser.error("--calibrate-only and --extract-only are mutually exclusive")
    selected_slice_widths = tuple(args.slice_width_px or SLICE_WIDTHS)
    selected_depth_statistics = tuple(args.depth_statistic or DEPTH_STATISTICS)
    reduced_geometry = (
        selected_slice_widths != SLICE_WIDTHS
        or selected_depth_statistics != DEPTH_STATISTICS
    )
    if reduced_geometry and not args.extract_only:
        parser.error(
            "Reduced structural extraction currently requires --extract-only; "
            "run the depth-scale experiment separately."
        )

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    geometry_path = output_root / "per_observation_geometry_variants.csv"
    if args.recompute_geometry and geometry_path.exists():
        geometry_path.unlink()
        print(f"Removed geometry cache for full recomputation: {geometry_path}", flush=True)
    pairs = sampled_parameter_pairs(
        args.parameter_pairs,
        args.seed,
        args.alpha_min,
        args.alpha_max,
        args.density_mean,
        args.density_std,
    )
    extraction = None
    if not args.calibrate_only:
        extraction = extract_geometry(
            output_root,
            Path(args.checkpoint).resolve(),
            args.device,
            Path(args.mask_manifest).resolve() if args.mask_manifest else None,
            args.reject_frame_edge_clipped,
            args.frame_edge_margin_px,
            selected_slice_widths,
            selected_depth_statistics,
        )
    results = None if args.extract_only else calibrate(output_root, pairs)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment_status": "in_sample_calibration_not_generalization_evaluation",
        "ground_truth_volume_berries": 10,
        "ground_truth_weight_berries": 11,
        "slice_widths_px": list(selected_slice_widths),
        "depth_statistics": list(selected_depth_statistics),
        "track_aggregations": list(TRACK_AGGREGATIONS),
        "alpha_distribution": {
            "type": "uniform",
            "minimum": args.alpha_min,
            "maximum": args.alpha_max,
        },
        "density_distribution": {
            "type": "gaussian",
            "mean_g_per_cm3": args.density_mean,
            "standard_deviation_g_per_cm3": args.density_std,
            "nonpositive_values": "rejected_and_resampled",
        },
        "random_seed": args.seed,
        "geometry_recomputed_from_scratch": args.recompute_geometry,
        "reject_frame_edge_clipped": args.reject_frame_edge_clipped,
        "frame_edge_margin_px": args.frame_edge_margin_px,
        "loss": "0.5 * volume MAPE on 10 berries + 0.5 * weight MAPE on 11 berries",
        "geometry_extraction": extraction,
        "calibration_skipped": args.extract_only,
        **(results or {}),
    }
    (output_root / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
