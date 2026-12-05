"""Compare FarmShare GPU smoke predictions with the frozen local CPU reference."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


KEYS = ["video_id", "track_id", "frame_index"]


def read_observations(path: Path) -> dict[tuple[str, int, int], dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = set(KEYS + ["slice_integration_status", "estimated_weight_g"])
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        observations: dict[tuple[str, int, int], dict[str, str]] = {}
        for row in reader:
            key = (row["video_id"], int(row["track_id"]), int(row["frame_index"]))
            if key in observations:
                raise ValueError(f"{path} contains duplicate observation key: {key}")
            observations[key] = row
    return observations


def run(args: argparse.Namespace) -> dict[str, object]:
    reference = read_observations(args.reference)
    candidate = read_observations(args.candidate)
    if len(reference) != args.expected_observations:
        raise RuntimeError(
            f"Expected {args.expected_observations} observations, found {len(reference)}"
        )
    if set(reference) != set(candidate):
        raise RuntimeError("Reference and candidate observation keys do not match")
    ordered_keys = sorted(reference)
    for key in ordered_keys:
        if (
            reference[key]["slice_integration_status"]
            != candidate[key]["slice_integration_status"]
        ):
            raise RuntimeError(
                f"Slice-integration status differs from the local reference at {key}"
            )
    reference_weight = np.asarray(
        [float(reference[key]["estimated_weight_g"]) for key in ordered_keys]
    )
    candidate_weight = np.asarray(
        [float(candidate[key]["estimated_weight_g"]) for key in ordered_keys]
    )
    if not np.isfinite(reference_weight).all() or not np.isfinite(candidate_weight).all():
        raise RuntimeError("Smoke outputs contain non-finite weights")
    difference = candidate_weight - reference_weight
    absolute = np.abs(difference)
    mean_absolute = float(absolute.mean())
    maximum_absolute = float(absolute.max())
    mean_signed = float(difference.mean())
    rmse = float(np.sqrt(np.mean(np.square(difference))))
    mean_relative = float(np.mean(absolute / np.maximum(np.abs(reference_weight), 1e-6)))
    passed = (
        mean_absolute <= args.max_mean_absolute_difference_g
        and maximum_absolute <= args.max_absolute_difference_g
        and mean_relative <= args.max_mean_relative_difference
    )
    result = {
        "status": "pass" if passed else "fail",
        "observation_count": len(reference),
        "mean_absolute_weight_difference_g": mean_absolute,
        "maximum_absolute_weight_difference_g": maximum_absolute,
        "mean_signed_weight_difference_g": mean_signed,
        "root_mean_squared_weight_difference_g": rmse,
        "mean_relative_weight_difference": mean_relative,
        "thresholds": {
            "max_mean_absolute_difference_g": args.max_mean_absolute_difference_g,
            "max_absolute_difference_g": args.max_absolute_difference_g,
            "max_mean_relative_difference": args.max_mean_relative_difference,
        },
        "reference": str(args.reference.resolve()),
        "candidate": str(args.candidate.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not passed:
        raise RuntimeError(f"FarmShare equivalence thresholds failed: {result}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-observations", type=int, default=36)
    parser.add_argument("--max-mean-absolute-difference-g", type=float, default=0.5)
    parser.add_argument("--max-absolute-difference-g", type=float, default=2.0)
    parser.add_argument("--max-mean-relative-difference", type=float, default=0.01)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
