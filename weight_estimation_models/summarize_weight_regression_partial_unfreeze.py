#!/usr/bin/env python3
"""Summarize the five GT-only partial-unfreezing runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/weight_regression_partial_unfreeze_gt_only_dec4"),
    )
    args = parser.parse_args()
    summaries = []
    for path in sorted(args.run_root.glob("*/best_summary.json")):
        summary = json.loads(path.read_text())
        history = summary.pop("best_history")
        summaries.append({**summary, **history})
    if len(summaries) != 5:
        raise ValueError(f"Expected five completed summaries, found {len(summaries)}")
    summary_dir = args.run_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_dir / "partial_unfreeze_scorecard.csv", summaries)
    lines = [
        "# GT-Only Partial-Unfreezing Screen",
        "",
        "Best fine-tuning epoch selected independently by internal-validation MAE.",
        "The 13-berry holdout set was not evaluated.",
        "",
        "| Run | Architecture | Split | Source epoch | Best FT epoch | Train MAE (g) | Validation MAE (g) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['run_id']} | {row['architecture']} | {row['split_profile']} | "
            f"{row['source_epoch']} | {row['best_fine_tune_epoch']} | "
            f"{row['train_mae_g']:.3f} | {row['validation_mae_g']:.3f} |"
        )
    (summary_dir / "PARTIAL_UNFREEZE_SCORECARD.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
