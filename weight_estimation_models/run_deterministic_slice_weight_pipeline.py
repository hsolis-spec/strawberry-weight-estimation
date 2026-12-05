"""Run deterministic slice-integration weight estimation on tracked video.

Input contract:
  * color-managed SDR video used by the detector/tracker;
  * YOLOv8 + BoT-SORT CSV with frame_index, track_id, confidence, and xyxy;
  * Apple Depth Pro checkpoint;
  * an explicit scientific-decision JSON file.

No density, hidden-thickness ratio, depth statistic, slice width, or track
aggregation is silently selected.  An incomplete config can be inspected with
``--check-config``; after the geometry choices are filled, the pipeline can
still emit reusable volume coefficients before alpha and density are chosen.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection_models.architecture_trials.run_track_mask_visual_experiment import (  # noqa: E402
    clamp_box,
    contour_refined_mask,
    red_color_mask,
)
from weight_estimation_models.deterministic_slice_integration import (  # noqa: E402
    aggregate_values,
    apply_physical_parameters,
    integrate_mask_slices,
)
from weight_estimation_models.run_depth_pro_on_tracked_strawberry_masks import (  # noqa: E402
    load_depth_pro_model,
    resolve_device,
    run_depth_pro_for_frame,
)
from weight_estimation_models.sam2_track_masks import (  # noqa: E402
    SAM2_MASK_METHOD,
    Sam2MaskStore,
    mask_bounds,
)


DEFAULT_CHECKPOINT = (
    PROJECT_ROOT / "weight_estimation_models/depth_pro_vendor/ml-depth-pro/checkpoints/depth_pro.pt"
)
REQUIRED_TRACK_COLUMNS = {"frame_index", "track_id", "confidence", "x1", "y1", "x2", "y2"}
FIXED_CONFIG = {
    "slice_axis": "principal_major_axis",
    "hidden_thickness_model": "alpha_times_visible_width",
    "density_model": "constant",
}
ALLOWED_MASK_METHODS = {"red_color_contour_refined_v1", SAM2_MASK_METHOD}
GEOMETRY_DECISIONS = ("slice_width_px", "depth_statistic", "depth_multiplier")
FINAL_DECISIONS = (
    "hidden_thickness_ratio_alpha",
    "density_g_per_cm3",
    "track_aggregation",
)
ALLOWED_DEPTH_STATISTICS = {"median", "mean", "percentile_05", "percentile_95"}
ALLOWED_AGGREGATIONS = {"median", "mean", "confidence_weighted_mean"}


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_tracks(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_TRACK_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Tracks CSV is missing columns: {sorted(missing)}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def unresolved(config: dict[str, Any], fields: tuple[str, ...]) -> list[str]:
    return [field for field in fields if config.get(field) is None]


def validate_config(config: dict[str, Any]) -> dict[str, list[str]]:
    for key, expected in FIXED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(f"Config {key!r} must be {expected!r}, got {config.get(key)!r}")
    if config.get("mask_method") not in ALLOWED_MASK_METHODS:
        raise ValueError(f"mask_method must be one of {sorted(ALLOWED_MASK_METHODS)}")

    geometry_fields = (
        GEOMETRY_DECISIONS
        if config.get("mask_method") == SAM2_MASK_METHOD
        else ("slice_width_px", "depth_statistic")
    )
    geometry_missing = unresolved(config, geometry_fields)
    final_missing = unresolved(config, FINAL_DECISIONS)
    if not geometry_missing:
        slice_width_px = float(config["slice_width_px"])
        if not np.isfinite(slice_width_px) or slice_width_px <= 0:
            raise ValueError("slice_width_px must be finite and greater than zero")
        if config["depth_statistic"] not in ALLOWED_DEPTH_STATISTICS:
            raise ValueError(
                f"depth_statistic must be one of {sorted(ALLOWED_DEPTH_STATISTICS)}"
            )
        depth_multiplier = float(config.get("depth_multiplier") or 1.0)
        if not np.isfinite(depth_multiplier) or depth_multiplier <= 0:
            raise ValueError("depth_multiplier must be finite and greater than zero")
    if config.get("hidden_thickness_ratio_alpha") is not None:
        alpha = float(config["hidden_thickness_ratio_alpha"])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("hidden_thickness_ratio_alpha must be greater than zero")
    if config.get("density_g_per_cm3") is not None:
        density = float(config["density_g_per_cm3"])
        if not np.isfinite(density) or density <= 0:
            raise ValueError("density_g_per_cm3 must be greater than zero")
    if config.get("track_aggregation") is not None:
        if config["track_aggregation"] not in ALLOWED_AGGREGATIONS:
            raise ValueError(
                f"track_aggregation must be one of {sorted(ALLOWED_AGGREGATIONS)}"
            )
    return {"geometry_blockers": geometry_missing, "final_estimate_blockers": final_missing}


def mask_for_track_box(
    frame_bgr: np.ndarray,
    row: dict[str, str],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = frame_bgr.shape[:2]
    box = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    left, top, right, bottom = clamp_box(box, width, height, margin_fraction=0.0)
    crop = frame_bgr[top:bottom, left:right]
    if crop.size == 0:
        return np.zeros((0, 0), dtype=np.uint8), (left, top, right, bottom)
    red = red_color_mask(crop)
    refined, _ = contour_refined_mask(crop, red)
    return refined, (left, top, right, bottom)


def sam2_mask_for_track_observation(
    frame_shape: tuple[int, int],
    row: dict[str, str],
    mask_store: Sam2MaskStore,
) -> tuple[np.ndarray, tuple[int, int, int, int], dict[str, str]]:
    """Load one full-frame SAM2 mask and crop to its own recovered extent."""

    video_id = str(row.get("video_id", ""))
    full_mask, observation = mask_store.load(
        video_id,
        int(row["track_id"]),
        int(row["frame_index"]),
        expected_shape=frame_shape,
    )
    bounds = mask_bounds(full_mask)
    if bounds is None:
        raise ValueError(
            f"SAM2 mask is empty for {(video_id, row['track_id'], row['frame_index'])}"
        )
    left, top, right, bottom = bounds
    return full_mask[top:bottom, left:right], bounds, observation.metadata


def aggregate_tracks(
    observation_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in observation_rows:
        if row["slice_integration_status"] != "ok":
            continue
        key = (str(row.get("video_id", "")), int(row["track_id"]))
        grouped.setdefault(key, []).append(row)

    methods = ["median", "mean", "confidence_weighted_mean"]
    output: list[dict[str, Any]] = []
    for (video_id, track_id), rows in sorted(grouped.items()):
        values = [float(row["unit_alpha_volume_cm3"]) for row in rows]
        confidences = [float(row["confidence"]) for row in rows]
        for method in methods:
            coefficient = aggregate_values(values, method, confidences)
            physical = apply_physical_parameters(
                coefficient,
                config.get("hidden_thickness_ratio_alpha"),
                config.get("density_g_per_cm3"),
            )
            output.append(
                {
                    "video_id": video_id,
                    "track_id": track_id,
                    "track_label": rows[0].get("track_label", ""),
                    "aggregation_method": method,
                    "is_selected_aggregation": method == config.get("track_aggregation"),
                    "input_observation_count": len(rows),
                    "first_frame_index": min(int(row["frame_index"]) for row in rows),
                    "last_frame_index": max(int(row["frame_index"]) for row in rows),
                    "unit_alpha_volume_cm3": coefficient,
                    "hidden_thickness_ratio_alpha": config.get(
                        "hidden_thickness_ratio_alpha"
                    ),
                    "density_g_per_cm3": config.get("density_g_per_cm3"),
                    **physical,
                }
            )
    return output


def run_pipeline(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    decisions = validate_config(config)
    if decisions["geometry_blockers"]:
        missing = ", ".join(decisions["geometry_blockers"])
        raise ValueError(f"Geometry decisions are unresolved: {missing}")

    video_path = Path(args.video).resolve()
    tracks_path = Path(args.tracks_csv).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    track_rows = read_tracks(tracks_path)
    if args.track_id:
        requested = set(args.track_id)
        track_rows = [row for row in track_rows if int(row["track_id"]) in requested]
    if args.max_observations is not None:
        track_rows = track_rows[: args.max_observations]
    if not track_rows:
        raise ValueError("No track observations matched the requested input.")

    mask_store = None
    mask_manifest_path = None
    if config["mask_method"] == SAM2_MASK_METHOD:
        if not args.mask_manifest:
            raise ValueError(
                f"--mask-manifest is required when mask_method is {SAM2_MASK_METHOD!r}"
            )
        mask_manifest_path = Path(args.mask_manifest).resolve()
        mask_store = Sam2MaskStore(mask_manifest_path)
        mask_store.validate_coverage(track_rows)

    by_frame: dict[int, list[dict[str, str]]] = {}
    for row in track_rows:
        by_frame.setdefault(int(row["frame_index"]), []).append(row)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    video_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    video_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    video_fps = float(capture.get(cv2.CAP_PROP_FPS))

    device = resolve_device(args.device)
    model, transform = load_depth_pro_model(checkpoint_path, device)
    observation_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    depth_dir = output_root / "depth_maps_npy"
    if args.save_depth_maps:
        depth_dir.mkdir(parents=True, exist_ok=True)

    frame_indices = sorted(by_frame)
    try:
        for position, frame_index in enumerate(frame_indices, start=1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
            depth_m, focal_length_px = run_depth_pro_for_frame(frame, model, transform)
            if depth_m.shape != frame.shape[:2]:
                raise RuntimeError(
                    "Depth Pro output does not match the video frame geometry: "
                    f"{depth_m.shape} != {frame.shape[:2]}. No implicit resize was applied."
                )
            if focal_length_px is None:
                raise RuntimeError(f"Depth Pro returned no focal length for frame {frame_index}")
            if args.save_depth_maps:
                np.save(depth_dir / f"frame_{frame_index:06d}_depth_m.npy", depth_m)

            for row in by_frame[frame_index]:
                mask_metadata: dict[str, str] = {}
                if mask_store is not None:
                    mask, (left, top, right, bottom), mask_metadata = (
                        sam2_mask_for_track_observation(frame.shape[:2], row, mask_store)
                    )
                else:
                    mask, (left, top, right, bottom) = mask_for_track_box(frame, row)
                depth_crop = depth_m[top:bottom, left:right]
                depth_multiplier = float(config.get("depth_multiplier") or 1.0)
                depth_crop = depth_crop * depth_multiplier
                if mask.shape != depth_crop.shape:
                    raise RuntimeError(
                        f"Mask/depth crop mismatch at frame {frame_index}, track {row['track_id']}"
                    )
                result = integrate_mask_slices(
                    mask=mask,
                    depth_m=depth_crop,
                    focal_length_px=float(focal_length_px),
                    slice_width_px=float(config["slice_width_px"]),
                    depth_statistic=config["depth_statistic"],
                )
                result_summary = result.to_summary_dict()
                result_summary.pop("status")
                physical = apply_physical_parameters(
                    result.unit_alpha_volume_cm3,
                    config.get("hidden_thickness_ratio_alpha"),
                    config.get("density_g_per_cm3"),
                )
                output_row = {
                    **row,
                    "mask_method": config["mask_method"],
                    "slice_axis": config["slice_axis"],
                    "hidden_thickness_model": config["hidden_thickness_model"],
                    "density_model": config["density_model"],
                    "depth_multiplier": depth_multiplier,
                    "mask_crop_x1": left,
                    "mask_crop_y1": top,
                    "mask_crop_x2": right,
                    "mask_crop_y2": bottom,
                    "sam2_mask_fraction_inside_detector_box": mask_metadata.get(
                        "mask_fraction_inside_detector_box", ""
                    ),
                    "slice_integration_status": result.status,
                    **result_summary,
                    "hidden_thickness_ratio_alpha": config.get(
                        "hidden_thickness_ratio_alpha"
                    ),
                    "density_g_per_cm3": config.get("density_g_per_cm3"),
                    **physical,
                }
                observation_rows.append(output_row)
                for component in result.slices:
                    slice_rows.append(
                        {
                            "video_id": row.get("video_id", ""),
                            "frame_index": frame_index,
                            "track_id": int(row["track_id"]),
                            "track_label": row.get("track_label", ""),
                            **asdict(component),
                        }
                    )
            print(
                f"Processed Depth Pro frame {position}/{len(frame_indices)}: {frame_index}",
                flush=True,
            )
    finally:
        capture.release()

    track_summary_rows = aggregate_tracks(observation_rows, config)
    write_csv(output_root / "per_observation_slice_estimates.csv", observation_rows)
    write_csv(output_root / "per_slice_components.csv", slice_rows)
    write_csv(output_root / "track_estimates_all_aggregations.csv", track_summary_rows)
    selected = [row for row in track_summary_rows if row["is_selected_aggregation"]]
    write_csv(output_root / "track_estimates_selected_aggregation.csv", selected)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "depth_pro_sam2_principal_axis_slice_integration"
        if config["mask_method"] == SAM2_MASK_METHOD
        else "depth_pro_red_contour_principal_axis_slice_integration",
        "video": str(video_path),
        "video_sha256": sha256(video_path),
        "tracks_csv": str(tracks_path),
        "tracks_csv_sha256": sha256(tracks_path),
        "mask_manifest": str(mask_manifest_path) if mask_manifest_path else None,
        "mask_manifest_sha256": sha256(mask_manifest_path)
        if mask_manifest_path
        else None,
        "depth_pro_checkpoint": str(checkpoint_path),
        "depth_pro_checkpoint_sha256": sha256(checkpoint_path),
        "video_width": video_width,
        "video_height": video_height,
        "video_fps": video_fps,
        "input_track_observation_count": len(track_rows),
        "unique_frame_count": len(frame_indices),
        "output_observation_count": len(observation_rows),
        "usable_observation_count": sum(
            row["slice_integration_status"] == "ok" for row in observation_rows
        ),
        "output_track_count": len(
            {(str(row.get("video_id", "")), int(row["track_id"])) for row in observation_rows}
        ),
        "config": config,
        "unresolved_decisions": decisions,
        "calibration_status": (
            "parameters_resolved_not_yet_validated"
            if not decisions["final_estimate_blockers"]
            else "incomplete_physical_parameters"
        ),
        "outputs": {
            "per_observation": str(output_root / "per_observation_slice_estimates.csv"),
            "per_slice": str(output_root / "per_slice_components.csv"),
            "all_track_aggregations": str(
                output_root / "track_estimates_all_aggregations.csv"
            ),
            "selected_track_aggregation": str(
                output_root / "track_estimates_selected_aggregation.csv"
            ),
        },
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video")
    parser.add_argument("--tracks-csv")
    parser.add_argument(
        "--mask-manifest",
        help="sam2_mask_manifest.csv produced by generate_sam2_track_masks.py",
    )
    parser.add_argument("--output-root")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "weight_estimation_models/deterministic_slice_config.example.json"),
    )
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--track-id", type=int, action="append")
    parser.add_argument("--max-observations", type=int)
    parser.add_argument("--save-depth-maps", action="store_true")
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = read_json(config_path)
    decisions = validate_config(config)
    if args.check_config:
        print(json.dumps({"config": str(config_path), **decisions}, indent=2))
        return

    missing_args = [name for name in ("video", "tracks_csv", "output_root") if not getattr(args, name)]
    if missing_args:
        parser.error("required unless --check-config: " + ", ".join(f"--{x.replace('_', '-')}" for x in missing_args))
    manifest = run_pipeline(args, config)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
