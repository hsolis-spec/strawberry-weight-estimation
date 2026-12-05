"""Evaluate the frozen 1,591-candidate set on LS001-LS010.

The 1,500 deterministic candidates use the completed 32-frame-per-berry
geometry. The 90 VGGT and one Direct SAM2 + Depth Pro candidate use their
already-computed held-out predictions. No parameter is fitted on the dev set.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.build_pruned_weight_candidate_registry import huber_loss
from weight_estimation_models.plot_final_pruned_candidate_performance import (
    FAMILY_LABELS,
    plot_candidate_map,
    write_csv,
)
from weight_estimation_models.run_deterministic_slice_depth_scale_experiment import (
    aggregate_geometry,
)


DEFAULT_REGISTRY = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_32frame_deterministic_8view_vggt_nov17"
    / "candidate_registry.csv"
)
DEFAULT_GEOMETRY_ROOT = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "deterministic_candidates_ls001_ls010_32frames"
)
DEFAULT_LEGACY_GEOMETRY = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "deterministic_candidates_ls001_ls010/batches"
    / "batch_000_frames_0000_0019/geometry"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov9/inputs"
    / "ls_weight_dev_measurements_ls001_ls010.csv"
)
DEFAULT_VGGT_PREDICTIONS = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "vggt_8view_candidates_ls001_ls010/combined_evaluation"
    / "all_10_dev_berry_weight_predictions.csv"
)
DEFAULT_VGGT_METRICS = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "vggt_8view_candidates_ls001_ls010/combined_evaluation"
    / "all_90_candidate_dev_metrics_with_ls009_fallback.csv"
)
DEFAULT_DIRECT_PREDICTIONS = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "direct_sam2_depthpro_ls001_ls010/direct_model_evaluation"
    / "direct_weight_predictions.csv"
)
DEFAULT_DIRECT_METRICS = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "direct_sam2_depthpro_ls001_ls010/direct_model_evaluation"
    / "direct_performance_metrics.json"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "final_pruned_32frame_deterministic_8view_vggt_ls001_ls010"
)

DETERMINISTIC_FAMILIES = {
    "red_contour_alpha_density_original_3600",
    "red_contour_alpha_depth_multiplier_top100_huber_x5_density",
    "sam2_alpha_depth_multiplier_top100_huber_x5_density",
}
VGGT_FAMILIES = {
    "vggt_convex_hull_zero_intercept",
    "vggt_convex_hull_affine",
    "vggt_voxel096_zero_intercept",
    "vggt_voxel096_affine",
    "vggt_voxel128_zero_intercept",
    "vggt_voxel128_affine",
    "vggt_voxel160_zero_intercept",
    "vggt_voxel160_affine",
    "vggt_voxel160_quadratic",
}
DIRECT_FAMILY = "direct_sam2_area_depthpro_huber_weight"
EXPECTED_BERRIES = [f"LS{index:03d}" for index in range(1, 11)]
EXPECTED_CANDIDATES = 1591
HUBER_DELTA_G = 5.0


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def load_selected_geometry(
    geometry_root: Path, legacy_geometry: Path
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, int]]:
    selection_rows = read_csv(geometry_root / "selection_manifest.csv")
    selected = {
        (row["video_id"], int(row["track_id"]), int(row["frame_index"])): row[
            "physical_berry_id"
        ]
        for row in selection_rows
    }
    if len(selected) != 320:
        raise RuntimeError(f"Expected 320 selected observations, found {len(selected)}")

    geometry_roots = [legacy_geometry]
    geometry_roots.extend(sorted((geometry_root / "batches").glob("*/geometry")))

    def collect(filename: str, expected_variants: int) -> list[dict[str, str]]:
        rows_by_variant: dict[tuple[Any, ...], dict[str, str]] = {}
        observation_keys: set[tuple[str, int, int]] = set()
        counts_by_berry: Counter[str] = Counter()
        for root in geometry_roots:
            path = root / filename
            if not path.is_file():
                continue
            for row in read_csv(path):
                observation_key = (
                    row["video_id"],
                    int(row["track_id"]),
                    int(row["frame_index"]),
                )
                berry_id = selected.get(observation_key)
                if berry_id is None:
                    continue
                if row["physical_berry_id"] != berry_id:
                    raise RuntimeError(
                        f"Berry mismatch for {observation_key}: "
                        f"{row['physical_berry_id']} != {berry_id}"
                    )
                variant_key = (
                    *observation_key,
                    float(row["slice_width_px"]),
                    row["depth_statistic"],
                )
                if variant_key in rows_by_variant:
                    raise RuntimeError(f"Duplicate geometry row: {variant_key}")
                if row.get("slice_integration_status") != "ok":
                    raise RuntimeError(f"Invalid geometry row: {variant_key}")
                value = float(row["unit_alpha_volume_cm3"])
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite geometry value: {variant_key}")
                rows_by_variant[variant_key] = row
                observation_keys.add(observation_key)

        for observation_key in observation_keys:
            counts_by_berry[selected[observation_key]] += 1
        if observation_keys != set(selected):
            missing = sorted(set(selected) - observation_keys)
            raise RuntimeError(f"Selected geometry is incomplete; missing {missing[:5]}")
        if set(counts_by_berry) != set(EXPECTED_BERRIES) or set(
            counts_by_berry.values()
        ) != {32}:
            raise RuntimeError(f"Expected 32 observations per berry: {counts_by_berry}")
        expected_rows = len(selected) * expected_variants
        if len(rows_by_variant) != expected_rows:
            raise RuntimeError(
                f"Expected {expected_rows:,} rows in {filename}, "
                f"found {len(rows_by_variant):,}"
            )
        return list(rows_by_variant.values())

    red = collect("red_contour_per_observation_geometry_variants.csv", 12)
    sam2 = collect("sam2_per_observation_geometry_variants.csv", 4)
    return red, sam2, {
        "selected_observation_count": len(selected),
        "selected_unique_frame_count": len({(key[0], key[2]) for key in selected}),
        "red_geometry_row_count": len(red),
        "sam2_geometry_row_count": len(sam2),
    }


def candidate_metrics(
    registry: list[dict[str, str]], predictions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    family_by_candidate = {row["candidate_id"]: row["family"] for row in registry}
    by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        by_candidate[str(row["candidate_id"])].append(row)
    metrics: list[dict[str, Any]] = []
    for candidate_id, family in family_by_candidate.items():
        rows = by_candidate[candidate_id]
        if len(rows) != len(EXPECTED_BERRIES):
            raise RuntimeError(
                f"Expected 10 predictions for {candidate_id}, found {len(rows)}"
            )
        if {row["physical_berry_id"] for row in rows} != set(EXPECTED_BERRIES):
            raise RuntimeError(f"Incomplete berry coverage for {candidate_id}")
        residuals = np.asarray(
            [float(row["signed_weight_error_g"]) for row in rows], dtype=np.float64
        )
        metrics.append(
            {
                "candidate_id": candidate_id,
                "family": family,
                "family_label": FAMILY_LABELS[family],
                "mean_signed_error_g": float(np.mean(residuals)),
                "mean_huber_loss": huber_loss(residuals, HUBER_DELTA_G),
                "huber_delta_g": HUBER_DELTA_G,
                "berry_count": len(rows),
            }
        )
    return sorted(metrics, key=lambda row: (row["family"], row["candidate_id"]))


def run(args: argparse.Namespace) -> dict[str, Any]:
    registry_path = Path(args.registry).resolve()
    geometry_root = Path(args.geometry_root).resolve()
    legacy_geometry = Path(args.legacy_geometry).resolve()
    measurements_path = Path(args.measurements).resolve()
    vggt_predictions_path = Path(args.vggt_predictions).resolve()
    vggt_metrics_path = Path(args.vggt_metrics).resolve()
    direct_predictions_path = Path(args.direct_predictions).resolve()
    direct_metrics_path = Path(args.direct_metrics).resolve()
    output_root = Path(args.output_root).resolve()

    registry = read_csv(registry_path)
    if len(registry) != EXPECTED_CANDIDATES:
        raise RuntimeError(f"Expected 1,591 candidates, found {len(registry):,}")
    family_by_candidate = {row["candidate_id"]: row["family"] for row in registry}
    family_counts = Counter(family_by_candidate.values())
    deterministic_candidates = {
        row["candidate_id"]
        for row in registry
        if row["family"] in DETERMINISTIC_FAMILIES
    }
    if len(deterministic_candidates) != 1500:
        raise RuntimeError(
            f"Expected 1,500 deterministic candidates, found {len(deterministic_candidates)}"
        )

    measurements = {
        row["physical_berry_id"]: float(row["recorded_weight_g"])
        for row in read_csv(measurements_path)
    }
    if sorted(measurements) != EXPECTED_BERRIES:
        raise RuntimeError(f"Expected LS001-LS010 measurements, found {sorted(measurements)}")

    red_rows, sam2_rows, geometry_summary = load_selected_geometry(
        geometry_root, legacy_geometry
    )
    red_coefficients, red_counts = aggregate_geometry(red_rows)
    sam2_coefficients, sam2_counts = aggregate_geometry(
        sam2_rows, slice_widths=(3.0,)
    )

    predictions: list[dict[str, Any]] = []
    for candidate in registry:
        candidate_id = candidate["candidate_id"]
        family = candidate["family"]
        if family not in DETERMINISTIC_FAMILIES:
            continue
        parameters = json.loads(candidate["parameters_json"])
        variant = (
            float(parameters["slice_width_px"]),
            parameters["depth_statistic"],
            parameters["track_aggregation"],
        )
        source = sam2_coefficients if family.startswith("sam2_") else red_coefficients
        source_counts = sam2_counts if family.startswith("sam2_") else red_counts
        if variant not in source:
            raise RuntimeError(f"Missing geometry variant {variant} for {candidate_id}")
        if set(source[variant]) != set(EXPECTED_BERRIES):
            raise RuntimeError(f"Incomplete geometry for {candidate_id}")
        if set(source_counts[variant].values()) != {32}:
            raise RuntimeError(f"Candidate does not use 32 views: {candidate_id}")
        for berry_id in EXPECTED_BERRIES:
            volume = (
                float(source[variant][berry_id])
                * float(parameters["hidden_thickness_ratio_alpha"])
            )
            if "depth_multiplier" in parameters:
                volume *= float(parameters["depth_multiplier"]) ** 3
            predicted = volume * float(parameters["density_g_per_ml"])
            truth = measurements[berry_id]
            residual = predicted - truth
            if not math.isfinite(predicted):
                raise RuntimeError(f"Non-finite prediction for {candidate_id}, {berry_id}")
            predictions.append(
                {
                    "candidate_id": candidate_id,
                    "family": family,
                    "physical_berry_id": berry_id,
                    "recorded_weight_g": truth,
                    "predicted_weight_g": predicted,
                    "signed_weight_error_g": residual,
                    "absolute_weight_error_g": abs(residual),
                    "evaluation_source": "32_frame_deterministic_geometry",
                }
            )

    vggt_rows = read_csv(vggt_predictions_path)
    vggt_candidates = {
        candidate_id
        for candidate_id, family in family_by_candidate.items()
        if family in VGGT_FAMILIES
    }
    if {row["candidate_id"] for row in vggt_rows} != vggt_candidates:
        raise RuntimeError("VGGT prediction candidates do not match the frozen registry")
    for source_row in vggt_rows:
        candidate_id = source_row["candidate_id"]
        berry_id = source_row["physical_berry_id"]
        predicted = float(source_row["predicted_weight_g"])
        truth = measurements[berry_id]
        residual = predicted - truth
        predictions.append(
            {
                "candidate_id": candidate_id,
                "family": family_by_candidate[candidate_id],
                "physical_berry_id": berry_id,
                "recorded_weight_g": truth,
                "predicted_weight_g": predicted,
                "signed_weight_error_g": residual,
                "absolute_weight_error_g": abs(residual),
                "evaluation_source": (
                    "8_view_vggt_existing_dev_prediction_ls009_threshold0_fallback"
                    if berry_id == "LS009"
                    else "8_view_vggt_existing_dev_prediction"
                ),
            }
        )

    direct_candidates = [
        candidate_id
        for candidate_id, family in family_by_candidate.items()
        if family == DIRECT_FAMILY
    ]
    if len(direct_candidates) != 1:
        raise RuntimeError(f"Expected one Direct candidate, found {direct_candidates}")
    direct_candidate = direct_candidates[0]
    for source_row in read_csv(direct_predictions_path):
        berry_id = source_row["physical_berry_id"]
        predicted = float(source_row["predicted_weight_g"])
        truth = measurements[berry_id]
        residual = predicted - truth
        predictions.append(
            {
                "candidate_id": direct_candidate,
                "family": DIRECT_FAMILY,
                "physical_berry_id": berry_id,
                "recorded_weight_g": truth,
                "predicted_weight_g": predicted,
                "signed_weight_error_g": residual,
                "absolute_weight_error_g": abs(residual),
                "evaluation_source": "direct_sam2_depthpro_existing_dev_prediction",
            }
        )

    expected_prediction_count = EXPECTED_CANDIDATES * len(EXPECTED_BERRIES)
    if len(predictions) != expected_prediction_count:
        raise RuntimeError(
            f"Expected {expected_prediction_count:,} predictions, "
            f"found {len(predictions):,}"
        )
    predictions.sort(key=lambda row: (row["candidate_id"], row["physical_berry_id"]))
    metrics = candidate_metrics(registry, predictions)

    metric_by_candidate = {row["candidate_id"]: row for row in metrics}
    for source_row in read_csv(vggt_metrics_path):
        actual = metric_by_candidate[source_row["candidate_id"]]
        if not math.isclose(
            float(actual["mean_huber_loss"]),
            float(source_row["mean_huber_loss_delta_5g"]),
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise RuntimeError(f"VGGT metric drift for {source_row['candidate_id']}")
    direct_source_metrics = json.loads(direct_metrics_path.read_text(encoding="utf-8"))
    direct_actual = metric_by_candidate[direct_candidate]
    if not math.isclose(
        float(direct_actual["mean_huber_loss"]),
        float(direct_source_metrics["mean_huber_loss"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise RuntimeError("Direct SAM2 + Depth Pro metric drift")

    output_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(registry_path, output_root / "frozen_candidate_registry.csv")
    write_csv(output_root / "berry_weight_predictions.csv", predictions)
    visualization_root = output_root / "visualizations"
    metrics_path = visualization_root / "candidate_performance_metrics.csv"
    graph_path = (
        visualization_root
        / "candidate_performance_map_32frameDeterministic_8viewVGGT_devLS001_LS010.png"
    )
    write_csv(metrics_path, metrics)
    plot_candidate_map(
        metrics,
        graph_path,
        berry_count=len(EXPECTED_BERRIES),
        title="Candidate Performance Map: Held-Out Dev Set (n=1,591)",
    )

    best = min(metrics, key=lambda row: (row["mean_huber_loss"], row["candidate_id"]))
    best_by_family = {}
    for family in FAMILY_LABELS:
        rows = [row for row in metrics if row["family"] == family]
        if rows:
            best_by_family[family] = min(
                rows, key=lambda row: (row["mean_huber_loss"], row["candidate_id"])
            )
    summary = {
        "evaluation_role": "held_out_development_set_no_candidate_refitting",
        "candidate_count": len(metrics),
        "berry_count": len(EXPECTED_BERRIES),
        "prediction_row_count": len(predictions),
        "huber_delta_g": HUBER_DELTA_G,
        "deterministic_candidate_count": len(deterministic_candidates),
        "deterministic_policy": (
            "32 shared SAM2-eligible temporally uniform fragment-aware frames per berry"
        ),
        "vggt_candidate_count": len(vggt_candidates),
        "vggt_policy": "8 full-resolution unclipped views; LS009 uses documented threshold-0 sensitivity fallback",
        "direct_candidate_count": len(direct_candidates),
        "family_counts": dict(sorted(family_counts.items())),
        "geometry": geometry_summary,
        "best_candidate_by_dev_huber": best,
        "best_candidate_by_family": best_by_family,
        "frozen_registry": str(registry_path),
        "predictions_csv": str(output_root / "berry_weight_predictions.csv"),
        "metrics_csv": str(metrics_path),
        "graph": str(graph_path),
    }
    (output_root / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        """# Held-out dev candidate performance map

This folder evaluates the unchanged 1,591-candidate registry on LS001-LS010.

- 1,500 deterministic candidates use exactly 32 selected observations per berry.
- 90 VGGT candidates use the existing eight-view dev reconstructions.
- The Direct SAM2 + Depth Pro candidate uses its existing dev predictions.
- No coefficient, density, calibration, pruning choice, or threshold was fit on
  dev labels.
- Huber delta is 5 g. Signed error is prediction minus measured weight.
- VGGT LS009 uses the previously documented confidence-threshold-0 sensitivity
  fallback.
""",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--geometry-root", type=Path, default=DEFAULT_GEOMETRY_ROOT)
    parser.add_argument("--legacy-geometry", type=Path, default=DEFAULT_LEGACY_GEOMETRY)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--vggt-predictions", type=Path, default=DEFAULT_VGGT_PREDICTIONS)
    parser.add_argument("--vggt-metrics", type=Path, default=DEFAULT_VGGT_METRICS)
    parser.add_argument("--direct-predictions", type=Path, default=DEFAULT_DIRECT_PREDICTIONS)
    parser.add_argument("--direct-metrics", type=Path, default=DEFAULT_DIRECT_METRICS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
