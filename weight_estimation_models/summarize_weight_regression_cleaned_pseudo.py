#!/usr/bin/env python3
"""Summarize the 12 cleaned-pseudo weight-regression runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = (
    PROJECT_ROOT / "runs/weight_regression_cleaned_pseudo_12x10_dec3/models"
)
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT / "runs/weight_regression_cleaned_pseudo_12x10_dec3/summary"
)


def display(value: object) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--expected-runs", type=int, default=12)
    parser.add_argument(
        "--description",
        default="Fresh 10-epoch training after removing all pseudo-labeled berries above 65 g.",
    )
    args = parser.parse_args()

    rows = [
        json.loads(path.read_text())
        for path in sorted(args.model_root.glob("*/regime_*/best_summary.json"))
    ]
    if len(rows) != args.expected_runs:
        raise ValueError(f"Expected {args.expected_runs} completed runs, found {len(rows)}")
    frame = pd.DataFrame(rows)
    frame["regime_index"] = frame["regime"].str.extract(r"regime_(\d+)").astype(int) + 1
    frame = frame.sort_values(["architecture", "regime_index"]).reset_index(drop=True)
    columns = [
        "architecture",
        "regime_index",
        "regime",
        "ground_truth_loss_weight",
        "weighted_gt_share_train",
        "best_epoch",
        "train_mae_g",
        "train_gt_mae_g",
        "train_pseudo_mae_g",
        "validation_weighted_mae_g",
        "validation_mae_g",
        "validation_gt_mae_g",
        "validation_pseudo_mae_g",
        "validation_rmse_g",
        "validation_mean_signed_error_g",
        "best_checkpoint",
    ]
    frame = frame[columns]
    args.output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_root / "weight_regression_cleaned_pseudo_scorecard.csv", index=False)
    (args.output_root / "weight_regression_cleaned_pseudo_scorecard.json").write_text(
        frame.to_json(orient="records", indent=2) + "\n"
    )

    lines = [
        "# Cleaned-Pseudo Weight Regression Screen",
        "",
        args.description,
        "Best epoch selected independently by weighted internal-validation MAE.",
        "The 13-berry holdout was not evaluated.",
        "",
        "| Architecture | Regime | GT coefficient | Weighted GT share | Best epoch | Overall val MAE (g) | GT-only val MAE (g) | Pseudo-only val MAE (g) | Weighted val MAE (g) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"| {row.architecture} | R{row.regime_index} | "
            f"{row.ground_truth_loss_weight:g} | "
            f"{100 * row.weighted_gt_share_train:.1f}% | {row.best_epoch} | "
            f"{display(row.validation_mae_g)} | {display(row.validation_gt_mae_g)} | "
            f"{display(row.validation_pseudo_mae_g)} | "
            f"{display(row.validation_weighted_mae_g)} |"
        )
    (args.output_root / "WEIGHT_REGRESSION_CLEANED_PSEUDO_SCORECARD.md").write_text(
        "\n".join(lines) + "\n"
    )
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
