"""Prune the original red-contour alpha/density family to its best 500 models.

Candidates are ranked by mean Huber loss over the 11 measured berry weights.
All other families pass through unchanged. The source 4,691-candidate dataset is
read-only; this script writes a separate final-pruned comparison dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.build_pruned_weight_candidate_registry import huber_loss


DEFAULT_INPUT_ROOT = PROJECT_ROOT / "reports/pruned_weight_candidates_nov6"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/final_pruned_weight_candidates_nov7"
TARGET_FAMILY = "red_contour_alpha_density_original_3600"
HUBER_DELTA_G = 5.0
KEEP_COUNT = 500
EXPECTED_BERRIES = 11


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rank_candidates(
    candidate_ids: list[str],
    predictions_by_candidate: dict[str, list[dict[str, str]]],
    delta_g: float = HUBER_DELTA_G,
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for candidate_id in candidate_ids:
        rows = predictions_by_candidate.get(candidate_id, [])
        if len(rows) != EXPECTED_BERRIES:
            raise RuntimeError(
                f"Expected {EXPECTED_BERRIES} predictions for {candidate_id}, "
                f"found {len(rows)}"
            )
        residuals = np.asarray(
            [float(row["predicted_weight_g"]) - float(row["recorded_weight_g"]) for row in rows],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(residuals)):
            raise RuntimeError(f"Non-finite weight residual found for {candidate_id}")
        ranked.append(
            {
                "candidate_id": candidate_id,
                "weight_huber_delta_g": delta_g,
                "weight_huber_loss": huber_loss(residuals, delta_g),
            }
        )
    ranked.sort(key=lambda row: (float(row["weight_huber_loss"]), row["candidate_id"]))
    for rank, row in enumerate(ranked, start=1):
        row["weight_huber_rank"] = rank
    return ranked


def run(input_root: Path, output_root: Path) -> dict[str, Any]:
    registry_path = input_root / "candidate_registry.csv"
    predictions_path = input_root / "berry_weight_predictions.csv"
    registry = read_csv(registry_path)
    predictions = read_csv(predictions_path)

    if len(registry) != 4691:
        raise RuntimeError(f"Expected 4,691 input candidates, found {len(registry):,}")
    if len(predictions) != 4691 * EXPECTED_BERRIES:
        raise RuntimeError(
            f"Expected {4691 * EXPECTED_BERRIES:,} input predictions, "
            f"found {len(predictions):,}"
        )

    predictions_by_candidate: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in predictions:
        predictions_by_candidate[row["candidate_id"]].append(row)

    target_rows = [row for row in registry if row["family"] == TARGET_FAMILY]
    if len(target_rows) != 3600:
        raise RuntimeError(f"Expected 3,600 target-family candidates, found {len(target_rows):,}")
    ranking = rank_candidates(
        [row["candidate_id"] for row in target_rows], predictions_by_candidate
    )
    ranking_by_id = {row["candidate_id"]: row for row in ranking}
    retained_target_ids = {row["candidate_id"] for row in ranking[:KEEP_COUNT]}
    discarded_target_ids = {row["candidate_id"] for row in ranking[KEEP_COUNT:]}

    output_registry: list[dict[str, Any]] = []
    for row in registry:
        candidate_id = row["candidate_id"]
        if row["family"] == TARGET_FAMILY:
            if candidate_id not in retained_target_ids:
                continue
            score = ranking_by_id[candidate_id]
            output_registry.append(
                {
                    **row,
                    "weight_huber_delta_g": score["weight_huber_delta_g"],
                    "weight_huber_loss": score["weight_huber_loss"],
                    "weight_huber_rank_within_original_family": score["weight_huber_rank"],
                    "second_pruning_status": "retained_top_500_by_weight_huber_loss",
                }
            )
        else:
            output_registry.append(
                {
                    **row,
                    "weight_huber_delta_g": "",
                    "weight_huber_loss": "",
                    "weight_huber_rank_within_original_family": "",
                    "second_pruning_status": "retained_unchanged_not_target_family",
                }
            )

    retained_ids = {row["candidate_id"] for row in output_registry}
    output_predictions = [
        row for row in predictions if row["candidate_id"] in retained_ids
    ]
    output_registry.sort(key=lambda row: row["candidate_id"])
    output_predictions.sort(key=lambda row: (row["candidate_id"], row["physical_berry_id"]))

    discarded_rows: list[dict[str, Any]] = []
    registry_by_id = {row["candidate_id"]: row for row in registry}
    for score in ranking[KEEP_COUNT:]:
        candidate_id = score["candidate_id"]
        discarded_rows.append(
            {
                **registry_by_id[candidate_id],
                **score,
                "second_pruning_status": "discarded_rank_below_top_500",
                "discard_reason": "weight_huber_rank_within_original_family_gt_500",
            }
        )

    expected_output_candidates = 1591
    if len(output_registry) != expected_output_candidates:
        raise RuntimeError(
            f"Expected {expected_output_candidates:,} output candidates, "
            f"found {len(output_registry):,}"
        )
    if len(retained_ids) != len(output_registry):
        raise RuntimeError("Output candidate IDs are not unique")
    if len(output_predictions) != expected_output_candidates * EXPECTED_BERRIES:
        raise RuntimeError(
            f"Expected {expected_output_candidates * EXPECTED_BERRIES:,} output predictions, "
            f"found {len(output_predictions):,}"
        )
    output_prediction_counts = Counter(row["candidate_id"] for row in output_predictions)
    if set(output_prediction_counts.values()) != {EXPECTED_BERRIES}:
        raise RuntimeError("Every retained candidate must have exactly 11 berry predictions")
    if len(discarded_rows) != 3100 or len(discarded_target_ids) != 3100:
        raise RuntimeError("Expected exactly 3,100 discarded target-family candidates")
    if [int(row["weight_huber_rank"]) for row in ranking[:KEEP_COUNT]] != list(
        range(1, KEEP_COUNT + 1)
    ):
        raise RuntimeError("Retained Huber ranks are not exactly 1 through 500")

    family_counts = dict(sorted(Counter(row["family"] for row in output_registry).items()))
    category_counts = dict(
        sorted(Counter(int(row["category_number"]) for row in output_registry).items())
    )
    expected_family_counts = {
        "direct_sam2_area_depthpro_huber_weight": 1,
        "red_contour_alpha_density_original_3600": 500,
        "red_contour_alpha_depth_multiplier_top100_huber_x5_density": 500,
        "sam2_alpha_depth_multiplier_top100_huber_x5_density": 500,
        "vggt_convex_hull_affine": 10,
        "vggt_convex_hull_zero_intercept": 10,
        "vggt_voxel096_affine": 10,
        "vggt_voxel096_zero_intercept": 10,
        "vggt_voxel128_affine": 10,
        "vggt_voxel128_zero_intercept": 10,
        "vggt_voxel160_affine": 10,
        "vggt_voxel160_quadratic": 10,
        "vggt_voxel160_zero_intercept": 10,
    }
    if family_counts != expected_family_counts:
        raise RuntimeError(f"Unexpected output family counts: {family_counts}")

    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "candidate_registry.csv", output_registry)
    write_csv(output_root / "berry_weight_predictions.csv", output_predictions)
    write_csv(
        output_root / "original_red_contour_alpha_density_weight_huber_ranking.csv",
        ranking,
    )
    write_csv(
        output_root / "retained_original_red_contour_alpha_density_top500.csv",
        ranking[:KEEP_COUNT],
    )
    write_csv(
        output_root / "discarded_original_red_contour_alpha_density_candidates.csv",
        discarded_rows,
    )

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "operation": "second_stage_pruning_only_no_model_refitting",
        "input_root": str(input_root.resolve()),
        "output_root": str(output_root.resolve()),
        "ranking_metric": {
            "name": "mean_huber_loss_on_weight_predictions",
            "delta_g": HUBER_DELTA_G,
            "ground_truth_berry_count": EXPECTED_BERRIES,
            "lower_is_better": True,
        },
        "input_candidate_count": len(registry),
        "target_family": TARGET_FAMILY,
        "target_family_input_count": len(target_rows),
        "target_family_retained_count": len(retained_target_ids),
        "target_family_discarded_count": len(discarded_target_ids),
        "output_candidate_count": len(output_registry),
        "output_prediction_count": len(output_predictions),
        "candidate_counts_by_category": category_counts,
        "candidate_counts_by_family": family_counts,
        "best_target_candidate": ranking[0],
        "retention_boundary_candidate": ranking[KEEP_COUNT - 1],
        "first_discarded_candidate": ranking[KEEP_COUNT],
        "source_preservation": (
            "The 4,691-candidate input and comprehensive historical archive were not modified."
        ),
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "README.md").write_text(
        "# Final Pruned Weight Candidates\n\n"
        "This folder contains the 1,591 candidates retained for visualization after "
        "the second pruning step. The original 3,600-candidate red-contour "
        "alpha/density family was ranked by mean weight Huber loss across all 11 "
        "measured berries using delta = 5 g; ranks 1-500 were retained. Every other "
        "candidate family passed through unchanged.\n\n"
        "No models were refit, no densities were resampled, and no predictions were "
        "recalculated. The source 4,691-candidate dataset and comprehensive historical "
        "archive remain unchanged.\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            run(args.input_root.resolve(), args.output_root.resolve()),
            indent=2,
            sort_keys=True,
        )
    )
