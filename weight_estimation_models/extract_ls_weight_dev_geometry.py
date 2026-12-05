"""Extract red-contour and SAM2 slice geometry with one Depth Pro pass."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.deterministic_slice_integration import integrate_mask_slices
from weight_estimation_models.multiview_reconstruction.prepare_inputs import (
    load_source_config,
    read_csv as read_required_csv,
)
from weight_estimation_models.run_depth_pro_on_tracked_strawberry_masks import (
    DEFAULT_CHECKPOINT,
    load_depth_pro_model,
    resolve_device,
    run_depth_pro_for_frame,
)
from weight_estimation_models.run_deterministic_slice_weight_pipeline import (
    mask_for_track_box,
    sam2_mask_for_track_observation,
)
from weight_estimation_models.sam2_track_masks import (
    SAM2_MASK_METHOD,
    Sam2MaskStore,
    mask_metadata_touches_frame_edge,
)


RED_MASK_METHOD = "red_color_contour_refined_v1"
DEPTH_STATISTICS = ("mean", "median", "percentile_05", "percentile_95")
FIELDS = [
    "mask_method",
    "video_id",
    "physical_berry_id",
    "track_id",
    "track_label",
    "frame_index",
    "timestamp_seconds",
    "confidence",
    "slice_width_px",
    "depth_statistic",
    "slice_integration_status",
    "unit_alpha_volume_cm3",
    "slice_count_total",
    "slice_count_used",
    "mask_pixel_count",
    "valid_depth_pixel_count",
    "valid_depth_fraction",
    "major_axis_length_px",
    "maximum_visible_width_px",
    "focal_length_px",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def mapping_lookup(mapping_path: Path) -> dict[tuple[str, int], str]:
    lookup: dict[tuple[str, int], str] = {}
    for row in read_csv(mapping_path):
        key = (row["video_id"], int(row["track_id"]))
        if key in lookup:
            raise ValueError(f"Duplicate dev mapping: {key}")
        lookup[key] = row["physical_berry_id"]
    return lookup


def geometry_rows(
    *,
    frame: Any,
    depth_m: Any,
    focal_length_px: float,
    track_row: dict[str, str],
    physical_berry_id: str,
    mask: Any,
    crop_box: tuple[int, int, int, int],
    mask_method: str,
    slice_widths: tuple[float, ...],
) -> list[dict[str, Any]]:
    left, top, right, bottom = crop_box
    depth_crop = depth_m[top:bottom, left:right]
    if mask.shape != depth_crop.shape:
        raise RuntimeError(
            f"Mask/depth mismatch at frame {track_row['frame_index']}, "
            f"track {track_row['track_id']}: {mask.shape} != {depth_crop.shape}"
        )
    rows: list[dict[str, Any]] = []
    for slice_width in slice_widths:
        for depth_statistic in DEPTH_STATISTICS:
            result = integrate_mask_slices(
                mask,
                depth_crop,
                focal_length_px,
                slice_width,
                depth_statistic,
            )
            summary = result.to_summary_dict()
            rows.append(
                {
                    "mask_method": mask_method,
                    "video_id": track_row["video_id"],
                    "physical_berry_id": physical_berry_id,
                    "track_id": int(track_row["track_id"]),
                    "track_label": track_row.get("track_label", ""),
                    "frame_index": int(track_row["frame_index"]),
                    "timestamp_seconds": track_row.get("timestamp_seconds", ""),
                    "confidence": float(track_row["confidence"]),
                    "slice_width_px": slice_width,
                    "depth_statistic": depth_statistic,
                    "slice_integration_status": result.status,
                    "unit_alpha_volume_cm3": (
                        "" if result.unit_alpha_volume_cm3 is None else result.unit_alpha_volume_cm3
                    ),
                    "slice_count_total": summary["slice_count_total"],
                    "slice_count_used": summary["slice_count_used"],
                    "mask_pixel_count": summary["mask_pixel_count"],
                    "valid_depth_pixel_count": summary["valid_depth_pixel_count"],
                    "valid_depth_fraction": summary["valid_depth_fraction"],
                    "major_axis_length_px": summary["major_axis_length_px"],
                    "maximum_visible_width_px": summary["maximum_visible_width_px"],
                    "focal_length_px": focal_length_px,
                }
            )
    return rows


def run(args: argparse.Namespace) -> dict[str, Any]:
    source_config = Path(args.source_config).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    mapping_path, sources = load_source_config(source_config)
    lookup = mapping_lookup(mapping_path)
    mask_store = Sam2MaskStore(Path(args.mask_manifest).resolve())

    selected: dict[str, dict[int, list[dict[str, str]]]] = {}
    source_by_video = {str(source["video_id"]): source for source in sources}
    all_rows: list[dict[str, str]] = []
    for video_id, source in source_by_video.items():
        by_frame: dict[int, list[dict[str, str]]] = {}
        tracks = read_required_csv(
            Path(source["tracks_csv"]),
            {"video_id", "frame_index", "track_id", "confidence", "x1", "y1", "x2", "y2"},
        )
        for row in tracks:
            key = (video_id, int(row["track_id"]))
            if key not in lookup:
                continue
            row["physical_berry_id"] = lookup[key]
            by_frame.setdefault(int(row["frame_index"]), []).append(row)
            all_rows.append(row)
        selected[video_id] = by_frame
    mask_store.validate_coverage(all_rows)

    red_path = output_root / "red_contour_per_observation_geometry_variants.csv"
    sam2_path = output_root / "sam2_per_observation_geometry_variants.csv"
    red_file = red_path.open("w", newline="", encoding="utf-8")
    sam2_file = sam2_path.open("w", newline="", encoding="utf-8")
    red_writer = csv.DictWriter(red_file, fieldnames=FIELDS)
    sam2_writer = csv.DictWriter(sam2_file, fieldnames=FIELDS)
    red_writer.writeheader()
    sam2_writer.writeheader()

    device = resolve_device(args.device)
    model, transform = load_depth_pro_model(Path(args.checkpoint).resolve(), device)
    processed_frames = 0
    red_observations = 0
    sam2_observations = 0
    rejected_edge = 0
    try:
        for video_id, by_frame in selected.items():
            source = source_by_video[video_id]
            video_path = Path(source["video"])
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"Could not open video: {video_path}")
            frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_indices = sorted(by_frame)
            try:
                for position, frame_index in enumerate(frame_indices, start=1):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"Could not read {video_id} frame {frame_index}")
                    depth_m, focal_length_px = run_depth_pro_for_frame(frame, model, transform)
                    if focal_length_px is None or depth_m.shape != frame.shape[:2]:
                        raise RuntimeError(f"Invalid Depth Pro output at frame {frame_index}")
                    for track_row in by_frame[frame_index]:
                        berry_id = track_row["physical_berry_id"]
                        red_mask, red_box = mask_for_track_box(frame, track_row)
                        for row in geometry_rows(
                            frame=frame,
                            depth_m=depth_m,
                            focal_length_px=float(focal_length_px),
                            track_row=track_row,
                            physical_berry_id=berry_id,
                            mask=red_mask,
                            crop_box=red_box,
                            mask_method=RED_MASK_METHOD,
                            slice_widths=(1.0, 2.0, 3.0),
                        ):
                            red_writer.writerow(row)
                        red_observations += 1

                        observation = mask_store.observation(
                            video_id, int(track_row["track_id"]), frame_index
                        )
                        if mask_metadata_touches_frame_edge(
                            observation.metadata, frame_width, frame_height, 0
                        ):
                            rejected_edge += 1
                            continue
                        sam2_mask, sam2_box, _ = sam2_mask_for_track_observation(
                            frame.shape[:2], track_row, mask_store
                        )
                        for row in geometry_rows(
                            frame=frame,
                            depth_m=depth_m,
                            focal_length_px=float(focal_length_px),
                            track_row=track_row,
                            physical_berry_id=berry_id,
                            mask=sam2_mask,
                            crop_box=sam2_box,
                            mask_method=SAM2_MASK_METHOD,
                            slice_widths=(3.0,),
                        ):
                            sam2_writer.writerow(row)
                        sam2_observations += 1
                    red_file.flush()
                    sam2_file.flush()
                    processed_frames += 1
                    if position == 1 or position % 25 == 0 or position == len(frame_indices):
                        print(
                            f"{video_id}: Depth Pro {position}/{len(frame_indices)} "
                            f"(frame {frame_index})",
                            flush=True,
                        )
            finally:
                capture.release()
    finally:
        red_file.close()
        sam2_file.close()

    manifest = {
        "evaluation_role": "held_out_development_set_geometry_no_refitting",
        "device": str(device),
        "source_config": str(source_config),
        "mask_manifest": str(Path(args.mask_manifest).resolve()),
        "unique_depth_pro_frame_count": processed_frames,
        "red_contour_observation_count": red_observations,
        "sam2_observation_count": sam2_observations,
        "sam2_frame_edge_rejected_observation_count": rejected_edge,
        "red_contour_geometry_csv": str(red_path),
        "sam2_geometry_csv": str(sam2_path),
        "red_contour_slice_widths_px": [1, 2, 3],
        "sam2_slice_widths_px": [3],
        "depth_statistics": list(DEPTH_STATISTICS),
    }
    (output_root / "geometry_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--mask-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
