#!/usr/bin/env python3
"""Combine the 14 weight-regression runs into one scorecard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/models"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/weight_regression_14x3_dec1/summary"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--expected-runs", type=int, default=14)
    parser.add_argument("--title", default="Three-Epoch Weight Regression Screen")
    parser.add_argument(
        "--selection-note",
        default="Best epoch selected independently for each run by internal-validation MAE.",
    )
    args = parser.parse_args()

    rows = []
    for path in sorted(args.model_root.glob("*/regime_*/best_summary.json")):
        payload = json.loads(path.read_text())
        rows.append(payload)
    if len(rows) != args.expected_runs:
        raise ValueError(f"Expected {args.expected_runs} completed runs, found {len(rows)}")
    frame = pd.DataFrame(rows)
    frame["regime_index"] = frame["regime"].str.extract(r"regime_(\d+)").astype(int)
    frame = frame.sort_values(["architecture", "regime_index"]).reset_index(drop=True)
    columns = [
        "architecture",
        "regime_index",
        "regime",
        "best_epoch",
        "unique_train_berries",
        "augmented_train_instances",
        "validation_berries",
        "train_mae_g",
        "train_rmse_g",
        "train_mean_signed_error_g",
        "train_r2",
        "validation_mae_g",
        "validation_rmse_g",
        "validation_mean_signed_error_g",
        "validation_r2",
        "optimization_mae_standardized",
        "best_checkpoint",
    ]
    frame = frame[columns]
    args.output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_root / "weight_regression_14_run_scorecard.csv", index=False)
    (args.output_root / "weight_regression_14_run_scorecard.json").write_text(
        frame.to_json(orient="records", indent=2) + "\n"
    )

    lines = [
        f"# {args.title}",
        "",
        args.selection_note,
        "The locked 13-berry final test set was not evaluated.",
        "",
        "| Architecture | Regime | Best epoch | Train MAE (g) | Validation MAE (g) | Validation RMSE (g) | Validation signed error (g) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples(index=False):
        lines.append(
            f"| {row.architecture} | {row.regime_index + 1} | {row.best_epoch} | "
            f"{row.train_mae_g:.3f} | {row.validation_mae_g:.3f} | "
            f"{row.validation_rmse_g:.3f} | {row.validation_mean_signed_error_g:+.3f} |"
        )
    (args.output_root / "WEIGHT_REGRESSION_14_RUN_SCORECARD.md").write_text(
        "\n".join(lines) + "\n"
    )
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
