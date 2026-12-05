"""Compare training-selected eight-view VGGT candidates with LS dev results."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


VGGT_PREFIX = "vggt_"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def huber(error: float, delta: float) -> float:
    absolute = abs(error)
    if absolute <= delta:
        return 0.5 * error**2
    return delta * (absolute - 0.5 * delta)


def metrics(rows: list[dict[str, str]], delta: float) -> dict[str, float | int]:
    errors = [float(row["predicted_weight_g"]) - float(row["recorded_weight_g"]) for row in rows]
    if not errors:
        raise ValueError("Cannot calculate metrics for no rows")
    return {
        "berry_count": len(errors),
        "mean_huber_loss_delta_5g": sum(huber(value, delta) for value in errors) / len(errors),
        "mean_signed_error_g": sum(errors) / len(errors),
        "mean_absolute_error_g": sum(abs(value) for value in errors) / len(errors),
        "rmse_g": math.sqrt(sum(value**2 for value in errors) / len(errors)),
    }


def candidate_metrics(
    predictions: list[dict[str, str]], delta: float
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in predictions:
        grouped.setdefault((row["candidate_id"], row["family"]), []).append(row)
    result = []
    for (candidate_id, family), rows in grouped.items():
        result.append(
            {
                "candidate_id": candidate_id,
                "family": family,
                **metrics(rows, delta),
            }
        )
    return sorted(result, key=lambda row: (str(row["family"]), str(row["candidate_id"])))


def run(args: argparse.Namespace) -> dict[str, Any]:
    delta = float(args.huber_delta_g)
    training_predictions = [
        row
        for row in read_csv(Path(args.training_predictions).resolve())
        if row["candidate_id"].startswith(("cat2_vggt_", "cat3_vggt_", "cat4_vggt_"))
    ]
    training_metrics = [
        row
        for row in read_csv(Path(args.training_metrics).resolve())
        if row["family"].startswith(VGGT_PREFIX)
    ]
    dev_predictions: list[dict[str, str]] = []
    for path in args.dev_prediction_csvs:
        dev_predictions.extend(read_csv(Path(path).resolve()))

    dev_keys = [(row["candidate_id"], row["physical_berry_id"]) for row in dev_predictions]
    if len(dev_keys) != len(set(dev_keys)):
        raise RuntimeError("Duplicate candidate/berry rows found in dev predictions")
    dev_berries = sorted({row["physical_berry_id"] for row in dev_predictions})
    if dev_berries != [f"LS{index:03d}" for index in range(1, 11)]:
        raise RuntimeError(f"Expected LS001-LS010, found: {dev_berries}")
    if len(dev_predictions) != 900:
        raise RuntimeError(f"Expected 90 x 10 dev predictions, found {len(dev_predictions)}")

    fallback_ids = set(args.fallback_berry_ids)
    strict_predictions = [
        row for row in dev_predictions if row["physical_berry_id"] not in fallback_ids
    ]
    full_candidate_metrics = candidate_metrics(dev_predictions, delta)
    strict_candidate_metrics = candidate_metrics(strict_predictions, delta)

    best_training_by_family: dict[str, dict[str, str]] = {}
    for row in training_metrics:
        family = row["family"]
        current = best_training_by_family.get(family)
        if current is None or float(row["mean_huber_loss"]) < float(current["mean_huber_loss"]):
            best_training_by_family[family] = row
    if len(best_training_by_family) != 9:
        raise RuntimeError(f"Expected nine VGGT families, found {len(best_training_by_family)}")

    registry = {row["candidate_id"]: row for row in read_csv(Path(args.registry).resolve())}
    training_by_candidate: dict[str, list[dict[str, str]]] = {}
    dev_by_candidate: dict[str, list[dict[str, str]]] = {}
    strict_by_candidate: dict[str, list[dict[str, str]]] = {}
    for row in training_predictions:
        training_by_candidate.setdefault(row["candidate_id"], []).append(row)
    for row in dev_predictions:
        dev_by_candidate.setdefault(row["candidate_id"], []).append(row)
    for row in strict_predictions:
        strict_by_candidate.setdefault(row["candidate_id"], []).append(row)

    comparison_rows: list[dict[str, Any]] = []
    for family in sorted(best_training_by_family):
        selection = best_training_by_family[family]
        candidate_id = selection["candidate_id"]
        train = metrics(training_by_candidate[candidate_id], delta)
        strict = metrics(strict_by_candidate[candidate_id], delta)
        full = metrics(dev_by_candidate[candidate_id], delta)
        reported_train_huber = float(selection["mean_huber_loss"])
        reported_train_signed = float(selection["mean_signed_error_g"])
        if not math.isclose(
            float(train["mean_huber_loss_delta_5g"]), reported_train_huber, abs_tol=1e-9
        ) or not math.isclose(
            float(train["mean_signed_error_g"]), reported_train_signed, abs_tol=1e-9
        ):
            raise RuntimeError(f"Training metric mismatch for {candidate_id}")
        comparison_rows.append(
            {
                "family": family,
                "family_label": selection["family_label"],
                "training_selected_candidate_id": candidate_id,
                "density_g_per_ml": registry[candidate_id]["density_g_per_ml"],
                "training_berry_count": train["berry_count"],
                "training_mean_huber_loss_delta_5g": train["mean_huber_loss_delta_5g"],
                "training_mean_signed_error_g": train["mean_signed_error_g"],
                "strict_dev_berry_count": strict["berry_count"],
                "strict_dev_mean_huber_loss_delta_5g": strict["mean_huber_loss_delta_5g"],
                "strict_dev_mean_signed_error_g": strict["mean_signed_error_g"],
                "full_dev_berry_count_with_ls009_fallback": full["berry_count"],
                "full_dev_mean_huber_loss_delta_5g": full["mean_huber_loss_delta_5g"],
                "full_dev_mean_signed_error_g": full["mean_signed_error_g"],
                "full_dev_minus_training_huber_loss": (
                    float(full["mean_huber_loss_delta_5g"])
                    - float(train["mean_huber_loss_delta_5g"])
                ),
                "ls009_status": "VGGT threshold-5 failure; threshold-0 sensitivity fallback",
            }
        )

    output_root = Path(args.output_root).resolve()
    write_csv(output_root / "all_10_dev_berry_weight_predictions.csv", dev_predictions)
    write_csv(output_root / "strict_9_dev_berry_weight_predictions.csv", strict_predictions)
    write_csv(output_root / "all_90_candidate_dev_metrics_with_ls009_fallback.csv", full_candidate_metrics)
    write_csv(output_root / "all_90_candidate_strict_9_dev_metrics.csv", strict_candidate_metrics)
    write_csv(output_root / "training_selected_family_comparison.csv", comparison_rows)
    summary = {
        "selection_rule": "lowest training Huber loss within each family; no dev-set selection",
        "training_berry_count": 11,
        "strict_dev_berry_count": 9,
        "full_dev_berry_count": 10,
        "fallback_berry_ids": sorted(fallback_ids),
        "family_count": 9,
        "candidate_count": 90,
        "huber_delta_g": delta,
        "ls009_note": (
            "The frozen confidence threshold of 5.0 removed every LS009 masked point. "
            "Its sensitivity-only result uses the separately preserved threshold-0 point cloud."
        ),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-predictions", required=True)
    parser.add_argument("--training-metrics", required=True)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--dev-prediction-csvs", nargs="+", required=True)
    parser.add_argument("--fallback-berry-ids", nargs="*", default=[])
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--huber-delta-g", type=float, default=5.0)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2, sort_keys=True))
