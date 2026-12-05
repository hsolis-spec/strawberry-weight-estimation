"""Prune reviewed Blue House tracks and select deterministic pseudo-label views."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.analyze_deterministic_frame_convergence import (
    select_track_rows,
)


DEFAULT_TRACKING_ROOT = (
    PROJECT_ROOT / "reports/blue_house_unmeasured_tracking_2026_10_24"
)
DEFAULT_REVIEW_CONFIG = (
    PROJECT_ROOT
    / "datasets/strawberry_weight_multisource/pseudo_label_sources"
    / "blue_house_2026_10_24/manual_track_review.json"
)
DEFAULT_CANDIDATE = (
    PROJECT_ROOT
    / "reports/weight_candidate_dev_evaluation_nov14_local"
    / "final_pruned_32frame_deterministic_8view_vggt_ls001_ls010"
    / "visualizations/selected_blue_house_labeler.json"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/blue_house_weight_pseudo_labels_nov20"


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def track_sort_key(label: str) -> tuple[str, int | str]:
    prefix = label.rstrip("0123456789")
    suffix = label[len(prefix) :]
    return prefix, int(suffix) if suffix else label


def run(args: argparse.Namespace) -> dict[str, Any]:
    tracking_root = args.tracking_root.resolve()
    output_root = args.output_root.resolve()
    review_path = args.review_config.resolve()
    candidate_path = args.candidate_config.resolve()

    review = json.loads(review_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate["candidate_id"] != args.expected_candidate_id:
        raise RuntimeError(
            f"Unexpected candidate {candidate['candidate_id']}; "
            f"expected {args.expected_candidate_id}"
        )

    inventory: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    retained_box_frames: dict[str, pd.DataFrame] = {}
    unique_frames: dict[tuple[str, int], dict[str, Any]] = {}
    video_summaries: list[dict[str, Any]] = []

    for video_id, rule in review["videos"].items():
        video_root = tracking_root / video_id
        boxes_path = video_root / "tracked_boxes.csv"
        run_summary_path = video_root / "run_summary.json"
        if not boxes_path.is_file() or not run_summary_path.is_file():
            raise FileNotFoundError(f"Missing tracking artifacts for {video_id}")

        boxes = pd.read_csv(boxes_path)
        run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
        width = float(run_summary["width"])
        height = float(run_summary["height"])
        processing_video = Path(run_summary["processing_video"])
        if not processing_video.is_file():
            raise FileNotFoundError(f"Missing processing video: {processing_video}")

        original_labels = set(boxes["track_label"].astype(str))
        false_positives = set(rule["excluded_false_positive_tracks"])
        unknown = false_positives - original_labels
        if unknown:
            raise RuntimeError(
                f"Review config names unknown tracks for {video_id}: {sorted(unknown)}"
            )

        cutoff = rule.get("exclusive_end_seconds")
        after_cutoff_labels: set[str] = set()
        if cutoff is not None:
            after_cutoff_labels = set(
                boxes.loc[
                    boxes["timestamp_seconds"] >= float(cutoff), "track_label"
                ].astype(str)
            ) - false_positives

        retained = boxes.loc[
            ~boxes["track_label"].astype(str).isin(false_positives)
        ].copy()
        if cutoff is not None:
            retained = retained.loc[
                retained["timestamp_seconds"] < float(cutoff)
            ].copy()

        edge_clipped = (
            (retained["x1"] <= args.edge_tolerance_px)
            | (retained["y1"] <= args.edge_tolerance_px)
            | (retained["x2"] >= width - args.edge_tolerance_px)
            | (retained["y2"] >= height - args.edge_tolerance_px)
        )
        retained["edge_clipped"] = edge_clipped
        retained_box_frames[video_id] = retained
        eligible = retained.loc[~retained["edge_clipped"]].copy()

        retained_labels = set(retained["track_label"].astype(str))
        eligible_labels = set(eligible["track_label"].astype(str))
        cutoff_only_labels = after_cutoff_labels - retained_labels

        for track_label in sorted(original_labels, key=track_sort_key):
            original_track = boxes.loc[
                boxes["track_label"].astype(str) == track_label
            ]
            retained_track = retained.loc[
                retained["track_label"].astype(str) == track_label
            ]
            eligible_track = eligible.loc[
                eligible["track_label"].astype(str) == track_label
            ]
            if track_label in false_positives:
                status = "excluded_false_positive"
            elif track_label in cutoff_only_labels:
                status = "excluded_after_video_cutoff"
            elif eligible_track.empty:
                status = "retained_no_nonclipped_views"
            else:
                status = "retained_eligible"
            inventory.append(
                {
                    "video_id": video_id,
                    "track_label": track_label,
                    "track_id": int(original_track.iloc[0]["track_id"]),
                    "status": status,
                    "original_observation_count": len(original_track),
                    "retained_observation_count": len(retained_track),
                    "eligible_nonclipped_observation_count": len(eligible_track),
                    "selected_observation_count": 0,
                }
            )

        inventory_lookup = {
            (row["video_id"], row["track_label"]): row for row in inventory
        }
        for track_label, track in eligible.groupby("track_label", sort=False):
            records = track.sort_values(["frame_index", "track_id"]).to_dict("records")
            selected = select_track_rows(records, args.max_views_per_track)
            inventory_lookup[(video_id, str(track_label))][
                "selected_observation_count"
            ] = len(selected)
            for rank, row in enumerate(selected, start=1):
                selected_row = dict(row)
                selected_row["selection_rank"] = rank
                selected_row["processing_video"] = str(processing_video)
                selected_rows.append(selected_row)
                frame_key = (video_id, int(row["frame_index"]))
                frame = unique_frames.setdefault(
                    frame_key,
                    {
                        "video_id": video_id,
                        "frame_index": int(row["frame_index"]),
                        "frame_number": int(row["frame_number"]),
                        "timestamp_seconds": float(row["timestamp_seconds"]),
                        "processing_video": str(processing_video),
                        "selected_track_count": 0,
                        "selected_track_labels": [],
                    },
                )
                frame["selected_track_count"] += 1
                frame["selected_track_labels"].append(str(track_label))

        video_summaries.append(
            {
                "video_id": video_id,
                "original_track_count": len(original_labels),
                "excluded_false_positive_track_count": len(false_positives),
                "excluded_after_cutoff_track_count": len(cutoff_only_labels),
                "retained_track_count": len(retained_labels),
                "eligible_track_count": len(eligible_labels),
                "retained_no_nonclipped_track_count": len(
                    retained_labels - eligible_labels
                ),
                "selected_observation_count": sum(
                    row["selected_observation_count"]
                    for row in inventory
                    if row["video_id"] == video_id
                ),
                "selected_unique_frame_count": sum(
                    1 for key in unique_frames if key[0] == video_id
                ),
                "exclusive_end_seconds": cutoff,
                "processing_video": str(processing_video),
            }
        )

    output_root.mkdir(parents=True, exist_ok=True)
    filtered_root = output_root / "filtered_tracks"
    filtered_root.mkdir(parents=True, exist_ok=True)
    for video_id, retained in retained_box_frames.items():
        retained.to_csv(filtered_root / f"{video_id}_retained_boxes.csv", index=False)

    inventory_fields = [
        "video_id",
        "track_label",
        "track_id",
        "status",
        "original_observation_count",
        "retained_observation_count",
        "eligible_nonclipped_observation_count",
        "selected_observation_count",
    ]
    write_csv(output_root / "track_inventory.csv", inventory, inventory_fields)

    selected_fields = [
        "video_id",
        "track_label",
        "track_id",
        "raw_tracker_id",
        "frame_index",
        "frame_number",
        "timestamp_seconds",
        "confidence",
        "class_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "width_px",
        "height_px",
        "source_detection_index",
        "edge_clipped",
        "selection_rank",
        "processing_video",
    ]
    write_csv(
        output_root / "selected_track_observations.csv",
        selected_rows,
        selected_fields,
    )

    unique_frame_rows = []
    for frame in sorted(unique_frames.values(), key=lambda row: (row["video_id"], row["frame_index"])):
        staged = dict(frame)
        staged["selected_track_labels"] = ";".join(
            sorted(set(frame["selected_track_labels"]), key=track_sort_key)
        )
        unique_frame_rows.append(staged)
    write_csv(
        output_root / "selected_unique_frames.csv",
        unique_frame_rows,
        [
            "video_id",
            "frame_index",
            "frame_number",
            "timestamp_seconds",
            "processing_video",
            "selected_track_count",
            "selected_track_labels",
        ],
    )

    summary = {
        "created_on": "2026-11-20",
        "stage": "manual pruning and 32-view selection; Depth Pro not started",
        "candidate_id": candidate["candidate_id"],
        "candidate_parameters": candidate["parameters"],
        "selection_policy": (
            f"Up to {args.max_views_per_track} temporally uniform, "
            "non-frame-edge-clipped observations per retained track"
        ),
        "edge_tolerance_px": args.edge_tolerance_px,
        "original_track_count": len(inventory),
        "excluded_false_positive_track_count": sum(
            row["status"] == "excluded_false_positive" for row in inventory
        ),
        "excluded_after_video_cutoff_track_count": sum(
            row["status"] == "excluded_after_video_cutoff" for row in inventory
        ),
        "retained_track_count": sum(row["status"].startswith("retained") for row in inventory),
        "eligible_track_count": sum(row["status"] == "retained_eligible" for row in inventory),
        "retained_no_nonclipped_track_count": sum(
            row["status"] == "retained_no_nonclipped_views" for row in inventory
        ),
        "selected_observation_count": len(selected_rows),
        "selected_unique_frame_count": len(unique_frame_rows),
        "review_config": str(review_path),
        "candidate_config": str(candidate_path),
        "videos": video_summaries,
    }
    (output_root / "selection_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    no_view_tracks = [
        f"{row['video_id']}/{row['track_label']}"
        for row in inventory
        if row["status"] == "retained_no_nonclipped_views"
    ]
    (output_root / "README.md").write_text(
        "# Blue House Weight Pseudo-Label Preparation\n\n"
        "Steps 1 and 2 are complete. Depth Pro inference has not started.\n\n"
        f"- Frozen candidate: `{candidate['candidate_id']}`\n"
        f"- Original tracks: {summary['original_track_count']}\n"
        f"- Manual false positives excluded: "
        f"{summary['excluded_false_positive_track_count']}\n"
        f"- Tracks excluded by the IMG_7134 cutoff: "
        f"{summary['excluded_after_video_cutoff_track_count']}\n"
        f"- Retained tracks: {summary['retained_track_count']}\n"
        f"- Tracks eligible for weight pseudo-labeling: "
        f"{summary['eligible_track_count']}\n"
        f"- Selected track observations: {summary['selected_observation_count']}\n"
        f"- Unique frames requiring Depth Pro: "
        f"{summary['selected_unique_frame_count']}\n\n"
        "Retained tracks without any non-edge-clipped view are preserved in the "
        "audit inventory but have no selected observations:\n\n"
        + "\n".join(f"- `{track}`" for track in no_view_tracks)
        + "\n\n"
        "The next step is checkpointed Depth Pro inference over "
        "`selected_unique_frames.csv`.\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-root", type=Path, default=DEFAULT_TRACKING_ROOT)
    parser.add_argument("--review-config", type=Path, default=DEFAULT_REVIEW_CONFIG)
    parser.add_argument("--candidate-config", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-views-per-track", type=int, default=32)
    parser.add_argument("--edge-tolerance-px", type=float, default=0.5)
    parser.add_argument(
        "--expected-candidate-id",
        default=(
            "cat1b_color_depthscale__sw2_percentile_95_median_pair019__density04"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
