"""Rebuild the final training candidate map with 32-frame deterministic predictions.

The deterministic predictions come from the validated frame-convergence analysis.
The revised eight-view VGGT fits and Direct SAM2 + Depth Pro prediction remain
unchanged so that only the deterministic frame policy differs from the prior map.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import shutil
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.plot_final_pruned_candidate_performance import (
    calculate_candidate_metrics,
    plot_candidate_map,
    write_csv,
)


DEFAULT_BASE_ROOT = (
    PROJECT_ROOT / "reports/final_pruned_weight_candidates_8view_vggt_nov17"
)
DEFAULT_CONVERGENCE_ROOT = (
    PROJECT_ROOT / "reports/deterministic_frame_convergence_nov17"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports/final_pruned_weight_candidates_32frame_deterministic_8view_vggt_nov17"
)
FRAME_COUNT = 32
EXPECTED_BERRIES = 11
EXPECTED_CANDIDATES = 1591

DETERMINISTIC_FAMILIES = {
    "red_contour_alpha_density_original_3600",
    "red_contour_alpha_depth_multiplier_top100_huber_x5_density",
    "sam2_alpha_depth_multiplier_top100_huber_x5_density",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def build(
    base_root: Path,
    convergence_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    registry = read_csv(base_root / "candidate_registry.csv")
    base_predictions = read_csv(base_root / "berry_weight_predictions.csv")
    delta_rows = read_csv(convergence_root / "berry_prediction_deltas.csv")

    if len(registry) != EXPECTED_CANDIDATES:
        raise RuntimeError(
            f"Expected {EXPECTED_CANDIDATES} registry rows, found {len(registry)}"
        )

    family_by_candidate = {row["candidate_id"]: row["family"] for row in registry}
    deterministic_candidates = {
        candidate_id
        for candidate_id, family in family_by_candidate.items()
        if family in DETERMINISTIC_FAMILIES
    }
    if len(deterministic_candidates) != 1500:
        raise RuntimeError(
            f"Expected 1,500 deterministic candidates, found {len(deterministic_candidates)}"
        )

    selected_deltas = [
        row for row in delta_rows if int(row["frame_count_per_berry"]) == FRAME_COUNT
    ]
    sampled_by_key: dict[tuple[str, str], float] = {}
    for row in selected_deltas:
        key = (row["candidate_id"], row["physical_berry_id"])
        if key in sampled_by_key:
            raise RuntimeError(f"Duplicate 32-frame prediction for {key}")
        sampled_by_key[key] = float(row["sampled_prediction_g"])

    expected_sampled_rows = len(deterministic_candidates) * EXPECTED_BERRIES
    if len(sampled_by_key) != expected_sampled_rows:
        raise RuntimeError(
            f"Expected {expected_sampled_rows:,} sampled predictions, "
            f"found {len(sampled_by_key):,}"
        )

    density_by_candidate = {
        row["candidate_id"]: float(row["density_g_per_ml"])
        for row in registry
        if row["candidate_id"] in deterministic_candidates
    }
    if len(density_by_candidate) != len(deterministic_candidates):
        raise RuntimeError("Every deterministic candidate must have a density value")

    rebuilt_predictions: list[dict[str, Any]] = []
    deterministic_rows_replaced = 0
    nondeterministic_rows_preserved = 0
    for base_row in base_predictions:
        candidate_id = base_row["candidate_id"]
        family = family_by_candidate[candidate_id]
        row: dict[str, Any] = dict(base_row)
        if family in DETERMINISTIC_FAMILIES:
            key = (candidate_id, base_row["physical_berry_id"])
            if key not in sampled_by_key:
                raise RuntimeError(f"Missing 32-frame prediction for {key}")
            predicted_weight = sampled_by_key[key]
            recorded_weight = float(base_row["recorded_weight_g"])
            signed_error = predicted_weight - recorded_weight
            row["predicted_weight_g"] = predicted_weight
            row["signed_weight_error_g"] = signed_error
            row["absolute_weight_error_g"] = abs(signed_error)
            row["predicted_volume_ml"] = (
                predicted_weight / density_by_candidate[candidate_id]
            )
            deterministic_rows_replaced += 1
        else:
            nondeterministic_rows_preserved += 1
        rebuilt_predictions.append(row)

    if deterministic_rows_replaced != 16500:
        raise RuntimeError(
            f"Expected 16,500 deterministic rows, replaced {deterministic_rows_replaced:,}"
        )
    if nondeterministic_rows_preserved != 1001:
        raise RuntimeError(
            f"Expected 1,001 preserved non-deterministic rows, found "
            f"{nondeterministic_rows_preserved:,}"
        )

    predictions_by_candidate: dict[str, int] = defaultdict(int)
    for row in rebuilt_predictions:
        predictions_by_candidate[str(row["candidate_id"])] += 1
    bad_counts = {
        candidate_id: count
        for candidate_id, count in predictions_by_candidate.items()
        if count != EXPECTED_BERRIES
    }
    if bad_counts:
        raise RuntimeError(f"Candidates without 11 predictions: {bad_counts}")

    metrics = calculate_candidate_metrics(registry, rebuilt_predictions)
    if len(metrics) != EXPECTED_CANDIDATES:
        raise RuntimeError(f"Expected 1,591 metrics rows, found {len(metrics)}")

    metric_by_candidate = {row["candidate_id"]: row for row in metrics}
    ranks_by_candidate: dict[str, int] = {}
    for family in sorted(set(family_by_candidate.values())):
        family_metrics = sorted(
            (row for row in metrics if row["family"] == family),
            key=lambda row: (row["mean_huber_loss"], row["candidate_id"]),
        )
        ranks_by_candidate.update(
            {row["candidate_id"]: rank for rank, row in enumerate(family_metrics, 1)}
        )

    rebuilt_registry: list[dict[str, Any]] = []
    for base_row in registry:
        row: dict[str, Any] = dict(base_row)
        candidate_id = base_row["candidate_id"]
        family = base_row["family"]
        if family in DETERMINISTIC_FAMILIES:
            frame_policy = (
                "32_shared_sam2_eligible_temporally_uniform_fragment_aware_frames"
            )
        elif family.startswith("vggt_"):
            frame_policy = "8_full_resolution_unclipped_views"
        else:
            frame_policy = "original_single_max_mask_area_view"
        row["training_evaluation_frame_policy"] = frame_policy
        row["revised_training_mean_signed_error_g"] = metric_by_candidate[candidate_id][
            "mean_signed_error_g"
        ]
        row["revised_training_mean_huber_loss"] = metric_by_candidate[candidate_id][
            "mean_huber_loss"
        ]
        row["revised_training_rank_within_retained_family"] = ranks_by_candidate[
            candidate_id
        ]
        rebuilt_registry.append(row)

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "candidate_registry.csv", rebuilt_registry)
    write_csv(output_root / "berry_weight_predictions.csv", rebuilt_predictions)

    visualization_root = output_root / "visualizations"
    metrics_path = visualization_root / "candidate_performance_metrics.csv"
    graph_path = (
        visualization_root
        / "candidate_performance_map_32frameDeterministic_8viewVGGT.png"
    )
    write_csv(metrics_path, metrics)
    plot_candidate_map(metrics, graph_path, berry_count=EXPECTED_BERRIES)

    source_fit_root = base_root / "vggt_8view_fits"
    target_fit_root = output_root / "vggt_8view_fits"
    if target_fit_root.exists():
        shutil.rmtree(target_fit_root)
    shutil.copytree(source_fit_root, target_fit_root)

    family_counts = Counter(row["family"] for row in registry)
    summary = {
        "candidate_count": len(registry),
        "berry_count": EXPECTED_BERRIES,
        "prediction_row_count": len(rebuilt_predictions),
        "huber_delta_g": 5.0,
        "deterministic_frame_count_per_berry": FRAME_COUNT,
        "deterministic_frame_policy": (
            "shared SAM2-eligible, temporally uniform, fragment-aware frames"
        ),
        "deterministic_candidate_count": len(deterministic_candidates),
        "deterministic_prediction_rows_replaced": deterministic_rows_replaced,
        "nondeterministic_prediction_rows_preserved": nondeterministic_rows_preserved,
        "vggt_policy": "8 full-resolution unclipped views; unchanged from base set",
        "direct_sam2_depth_pro_policy": "unchanged from base set",
        "base_candidate_root": str(base_root),
        "convergence_source_root": str(convergence_root),
        "family_counts": dict(sorted(family_counts.items())),
        "graph": str(graph_path),
        "metrics": str(metrics_path),
    }
    with (output_root / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")

    readme = f"""# Final pruned training candidates: 32-frame deterministic revision

This folder contains the revised 1,591-candidate training evaluation across the
same 11 ground-truth berries used in the prior candidate performance map.

- The 1,500 deterministic candidates use exactly {FRAME_COUNT} shared frames per
  physical berry. Frames are SAM2-eligible and selected for uniform temporal and
  tracker-fragment coverage.
- The 90 VGGT candidates retain their previously fitted eight-view,
  full-resolution predictions.
- The Direct SAM2 + Depth Pro candidate is unchanged.
- No candidates were added, removed, refit, or repruned.
- Huber delta is 5 g.

The deterministic 32-frame values come from the independently validated
convergence output at `{convergence_root}`. Its all-frame recomputation matched
all 1,500 frozen baselines exactly before frame sampling.
"""
    (output_root / "README.md").write_text(readme, encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-root", type=Path, default=DEFAULT_BASE_ROOT)
    parser.add_argument(
        "--convergence-root", type=Path, default=DEFAULT_CONVERGENCE_ROOT
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = build(
        args.base_root.resolve(),
        args.convergence_root.resolve(),
        args.output_root.resolve(),
    )
    print(json.dumps(result, indent=2))
