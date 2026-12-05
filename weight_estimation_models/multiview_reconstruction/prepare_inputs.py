"""Prepare tracked-strawberry views using the shared full-frame SAM2 masks.

The full frame is retained for audit and global-scene trials. A box-centered
context and tight crops are retained for audit, but VGGT uses the unmodified
full frames so camera geometry is not changed independently on every view.
Frame selection is deterministic, temporally uniform, and guarantees one view
from each tracker fragment when possible.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.common import (  # noqa: E402
    SCHEMA_VERSION,
    read_json,
    repeat_track_rows_to_count,
    select_track_rows,
    utc_now,
    write_csv,
    write_json,
)
from weight_estimation_models.sam2_track_masks import (  # noqa: E402
    SAM2_MASK_METHOD,
    Sam2MaskStore,
    mask_bounds,
    mask_metadata_touches_frame_edge,
)


REQUIRED_MAPPING = {"physical_berry_id", "video_id", "track_id"}
REQUIRED_TRACKS = {
    "frame_index",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
}


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        return list(reader)


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def load_source_config(path: Path) -> tuple[Path, list[dict[str, Any]]]:
    config = read_json(path)
    config_root = path.resolve().parent
    mapping_path = resolve(config_root, str(config["mapping_csv"]))
    sources = list(config.get("sources", []))
    if not sources:
        raise ValueError("Source config must contain at least one source")
    for source in sources:
        source["video"] = str(resolve(config_root, str(source["video"])))
        source["tracks_csv"] = str(resolve(config_root, str(source["tracks_csv"])))
    return mapping_path, sources


def video_dimensions(path: Path) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read video dimensions: {path}")
    return width, height


def square_context_box(
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    scale: float,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    side = max(right - left, bottom - top) * scale
    context_left = max(0, int(round(center_x - side / 2.0)))
    context_top = max(0, int(round(center_y - side / 2.0)))
    context_right = min(frame_width, int(round(center_x + side / 2.0)))
    context_bottom = min(frame_height, int(round(center_y + side / 2.0)))
    return context_left, context_top, context_right, context_bottom


def build_requests(
    mapping_rows: list[dict[str, str]],
    sources: list[dict[str, Any]],
    max_views: int,
    mask_store: Sam2MaskStore,
    source_dimensions: dict[str, tuple[int, int]],
    reject_frame_edge_clipped: bool,
    frame_edge_margin_px: int,
    repeat_to_max_views: bool,
    fallback_to_clipped_if_no_eligible: bool,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, list[dict[str, Any]]]]]:
    source_by_video = {str(source["video_id"]): source for source in sources}
    mapping_by_berry: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in mapping_rows:
        mapping_by_berry[row["physical_berry_id"]].append(row)

    berries: dict[str, dict[str, Any]] = {}
    requests: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for berry_id, berry_mapping in sorted(mapping_by_berry.items()):
        video_ids = {row["video_id"] for row in berry_mapping}
        if len(video_ids) != 1:
            raise ValueError(f"{berry_id} maps to multiple videos: {sorted(video_ids)}")
        video_id = next(iter(video_ids))
        source = source_by_video.get(video_id)
        if source is None:
            raise ValueError(f"No video source configured for {video_id}")
        track_rows = read_csv(Path(source["tracks_csv"]), REQUIRED_TRACKS)
        wanted_ids = {int(row["track_id"]) for row in berry_mapping}
        candidates = [row for row in track_rows if int(row["track_id"]) in wanted_ids]
        usable_candidates: list[dict[str, str]] = []
        eligible_candidates: list[dict[str, str]] = []
        rejected_unusable_mask_count = 0
        rejected_edge_count = 0
        frame_width, frame_height = source_dimensions[video_id]
        for candidate in candidates:
            observation = mask_store.observation(
                video_id,
                int(candidate["track_id"]),
                int(candidate["frame_index"]),
            )
            if observation.mask_status != "ok":
                rejected_unusable_mask_count += 1
                continue
            usable_candidates.append(candidate)
            touches_edge = mask_metadata_touches_frame_edge(
                observation.metadata,
                frame_width,
                frame_height,
                frame_edge_margin_px,
            )
            if reject_frame_edge_clipped and touches_edge:
                rejected_edge_count += 1
                continue
            eligible_candidates.append(candidate)
        frame_edge_fallback_used = False
        if (
            not eligible_candidates
            and usable_candidates
            and reject_frame_edge_clipped
            and fallback_to_clipped_if_no_eligible
        ):
            eligible_candidates = usable_candidates
            frame_edge_fallback_used = True
        selected_unique = select_track_rows(eligible_candidates, max_views=max_views)
        if not selected_unique:
            raise ValueError(
                f"No eligible tracking rows found for {berry_id}: {sorted(wanted_ids)}"
            )
        selected = (
            repeat_track_rows_to_count(selected_unique, max_views)
            if repeat_to_max_views
            else selected_unique
        )

        first = berry_mapping[0]
        berries[berry_id] = {
            "physical_berry_id": berry_id,
            "video_id": video_id,
            "source_video": str(source["video"]),
            "source_tracks_csv": str(source["tracks_csv"]),
            "track_ids": sorted(wanted_ids),
            "recorded_weight_g": first.get("recorded_weight_g") or None,
            "recorded_volume_ml": first.get("recorded_volume_ml") or None,
            "candidate_observation_count": len(candidates),
            "eligible_observation_count": len(eligible_candidates),
            "rejected_unusable_mask_observation_count": rejected_unusable_mask_count,
            "rejected_frame_edge_observation_count": rejected_edge_count,
            "frame_edge_fallback_used": frame_edge_fallback_used,
            "selected_unique_view_count": len(selected_unique),
            "repeated_view_count": len(selected) - len(selected_unique),
            "requested_view_count": len(selected),
            "views": [],
        }
        source_occurrences: dict[tuple[int, int], int] = defaultdict(int)
        for row in selected:
            source_key = (int(row["frame_index"]), int(row["track_id"]))
            repeat_index = source_occurrences[source_key]
            source_occurrences[source_key] += 1
            requests[video_id][int(row["frame_index"])].append(
                {
                    "physical_berry_id": berry_id,
                    "track_row": row,
                    "source_repeat_index": repeat_index,
                }
            )
    return berries, requests


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    source_config = Path(args.source_config).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty; use a new path to preserve provenance: {output_root}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    mapping_path, sources = load_source_config(source_config)
    mapping_rows = read_csv(mapping_path, REQUIRED_MAPPING)
    mask_manifest = Path(args.mask_manifest).resolve()
    mask_store = Sam2MaskStore(mask_manifest)
    source_by_video = {str(source["video_id"]): source for source in sources}
    source_dimensions = {
        video_id: video_dimensions(Path(source["video"]))
        for video_id, source in source_by_video.items()
    }
    berries, requests = build_requests(
        mapping_rows,
        sources,
        args.max_views_per_berry,
        mask_store,
        source_dimensions,
        args.reject_frame_edge_clipped,
        args.frame_edge_margin_px,
        args.repeat_to_max_views,
        args.fallback_to_clipped_if_no_eligible,
    )

    for video_id, frames_to_requests in requests.items():
        source = source_by_video[video_id]
        video_path = Path(source["video"])
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        wanted_frames = set(frames_to_requests)
        maximum_frame = max(wanted_frames)
        frame_index = 0
        while frame_index <= maximum_frame:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index in wanted_frames:
                for request in frames_to_requests[frame_index]:
                    berry = berries[request["physical_berry_id"]]
                    row = request["track_row"]
                    full_mask, mask_observation = mask_store.load(
                        video_id,
                        int(row["track_id"]),
                        frame_index,
                        expected_shape=frame.shape[:2],
                    )
                    recovered_bounds = mask_bounds(full_mask)
                    if recovered_bounds is None:
                        continue
                    left, top, right, bottom = recovered_bounds
                    local_mask = full_mask[top:bottom, left:right]
                    mask_area = int(np.count_nonzero(full_mask))
                    if mask_area < args.min_mask_pixels:
                        continue
                    crop = frame[top:bottom, left:right]
                    if crop.size == 0:
                        continue
                    context_box = square_context_box(
                        (left, top, right, bottom),
                        frame.shape[1],
                        frame.shape[0],
                        args.context_scale,
                    )
                    context_left, context_top, context_right, context_bottom = context_box
                    context_crop = frame[
                        context_top:context_bottom, context_left:context_right
                    ]
                    view_index = len(berry["views"])
                    stem = f"view_{view_index:03d}_frame_{frame_index:06d}"
                    berry_dir = output_root / "berries" / berry["physical_berry_id"]
                    full_image_path = berry_dir / "images" / f"{stem}.png"
                    full_mask_path = berry_dir / "masks" / f"{stem}.png"
                    crop_path = berry_dir / "crops" / f"{stem}.png"
                    crop_mask_path = berry_dir / "crop_masks" / f"{stem}.png"
                    context_path = berry_dir / "context_images" / f"{stem}.png"
                    context_mask_path = berry_dir / "context_masks" / f"{stem}.png"
                    for parent in {
                        full_image_path.parent,
                        full_mask_path.parent,
                        crop_path.parent,
                        crop_mask_path.parent,
                        context_path.parent,
                        context_mask_path.parent,
                    }:
                        parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(full_image_path), frame)
                    cv2.imwrite(str(full_mask_path), full_mask)
                    cv2.imwrite(str(crop_path), crop)
                    cv2.imwrite(str(crop_mask_path), local_mask)
                    context_mask = full_mask[
                        context_top:context_bottom, context_left:context_right
                    ]
                    cv2.imwrite(str(context_path), context_crop)
                    cv2.imwrite(str(context_mask_path), context_mask)
                    berry["views"].append(
                        {
                            "view_index": view_index,
                            "frame_index": frame_index,
                            "timestamp_seconds": frame_index / fps if fps > 0 else None,
                            "track_id": int(row["track_id"]),
                            "source_repeat_index": int(request["source_repeat_index"]),
                            "is_repeated_view": bool(request["source_repeat_index"]),
                            "detector_confidence": float(row["confidence"]),
                            "box_xyxy": [
                                float(row["x1"]),
                                float(row["y1"]),
                                float(row["x2"]),
                                float(row["y2"]),
                            ],
                            "mask_box_xyxy": [left, top, right, bottom],
                            "context_box_xyxy": list(context_box),
                            "mask_area_px": mask_area,
                            "frame_edge_clipped": mask_metadata_touches_frame_edge(
                                mask_observation.metadata,
                                frame.shape[1],
                                frame.shape[0],
                                args.frame_edge_margin_px,
                            ),
                            "sam2_mask_fraction_inside_detector_box": (
                                mask_observation.metadata.get(
                                    "mask_fraction_inside_detector_box", ""
                                )
                            ),
                            "full_image": str(full_image_path.relative_to(output_root)),
                            "full_mask": str(full_mask_path.relative_to(output_root)),
                            "crop_image": str(crop_path.relative_to(output_root)),
                            "crop_mask": str(crop_mask_path.relative_to(output_root)),
                            "context_image": str(context_path.relative_to(output_root)),
                            "context_mask": str(context_mask_path.relative_to(output_root)),
                        }
                    )
            frame_index += 1
        capture.release()
        missing = sorted(wanted_frames - set(range(frame_index)))
        if missing:
            raise RuntimeError(f"Video ended before requested frames for {video_id}: {missing[:5]}")

    summary_rows: list[dict[str, Any]] = []
    for berry_id, berry in berries.items():
        if not berry["views"]:
            raise RuntimeError(f"Every selected SAM2 mask was empty for {berry_id}")
        berry_manifest = {
            "schema_version": SCHEMA_VERSION,
            "created_utc": utc_now(),
            "mask_method": SAM2_MASK_METHOD,
            "mask_manifest": str(mask_manifest),
            "frame_selection": (
                "reject_frame_edge_clipped_then_uniform_time_with_track_fragment_coverage"
                if args.reject_frame_edge_clipped
                else "uniform_time_with_track_fragment_coverage"
            ),
            "context_scale": args.context_scale,
            **berry,
        }
        berry_manifest_path = output_root / "berries" / berry_id / "manifest.json"
        write_json(berry_manifest_path, berry_manifest)
        write_csv(output_root / "berries" / berry_id / "views.csv", berry["views"])
        summary_rows.append(
            {
                "physical_berry_id": berry_id,
                "video_id": berry["video_id"],
                "track_ids": ";".join(str(value) for value in berry["track_ids"]),
                "recorded_weight_g": berry["recorded_weight_g"],
                "recorded_volume_ml": berry["recorded_volume_ml"],
                "candidate_observation_count": berry["candidate_observation_count"],
                "eligible_observation_count": berry["eligible_observation_count"],
                "rejected_unusable_mask_observation_count": berry[
                    "rejected_unusable_mask_observation_count"
                ],
                "rejected_frame_edge_observation_count": berry[
                    "rejected_frame_edge_observation_count"
                ],
                "frame_edge_fallback_used": berry["frame_edge_fallback_used"],
                "selected_unique_view_count": berry["selected_unique_view_count"],
                "repeated_view_count": berry["repeated_view_count"],
                "prepared_view_count": len(berry["views"]),
                "manifest": str(berry_manifest_path.relative_to(output_root)),
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": utc_now(),
        "source_config": str(source_config),
        "mapping_csv": str(mapping_path),
        "mask_method": SAM2_MASK_METHOD,
        "mask_manifest": str(mask_manifest),
        "max_views_per_berry": args.max_views_per_berry,
        "repeat_to_max_views": args.repeat_to_max_views,
        "fallback_to_clipped_if_no_eligible": args.fallback_to_clipped_if_no_eligible,
        "reject_frame_edge_clipped": args.reject_frame_edge_clipped,
        "frame_edge_margin_px": args.frame_edge_margin_px,
        "min_mask_pixels": args.min_mask_pixels,
        "context_scale": args.context_scale,
        "physical_berry_count": len(berries),
        "prepared_view_count": sum(len(berry["views"]) for berry in berries.values()),
        "berries": summary_rows,
    }
    write_json(output_root / "dataset_manifest.json", manifest)
    write_csv(output_root / "berries.csv", summary_rows)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--mask-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-views-per-berry", type=int, default=16)
    parser.add_argument(
        "--repeat-to-max-views",
        action="store_true",
        help=(
            "Deterministically repeat evenly spaced source observations so every "
            "berry has exactly --max-views-per-berry prepared views."
        ),
    )
    parser.add_argument(
        "--fallback-to-clipped-if-no-eligible",
        action="store_true",
        help=(
            "If strict edge rejection removes every usable view for a berry, use "
            "its clipped views and record the fallback in the output manifests."
        ),
    )
    parser.add_argument(
        "--reject-frame-edge-clipped",
        action="store_true",
        help="Exclude observations whose SAM2 foreground touches the image boundary.",
    )
    parser.add_argument("--frame-edge-margin-px", type=int, default=0)
    parser.add_argument("--min-mask-pixels", type=int, default=25)
    parser.add_argument("--context-scale", type=float, default=4.0)
    return parser.parse_args()


if __name__ == "__main__":
    result = prepare(parse_args())
    print(
        f"Prepared {result['prepared_view_count']} views for "
        f"{result['physical_berry_count']} physical berries"
    )
