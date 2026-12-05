"""Extract maximum-area SAM2 and masked Depth Pro features per physical berry."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.run_depth_pro_on_tracked_strawberry_masks import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    depth_preview,
    load_depth_pro_model,
    resolve_device,
    run_depth_pro_for_frame,
    write_rows,
)


DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT / "reports/sam2_vggt_reconstruction_oct28/prepared_inputs_16views"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "reports/final_weight_prototypes_nov5"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def resolve_asset(input_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else input_root / path


def mask_touches_edge(mask_path: Path) -> bool:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None or not np.any(mask > 0):
        return True
    selected = mask > 0
    return bool(
        selected[0].any()
        or selected[-1].any()
        or selected[:, 0].any()
        or selected[:, -1].any()
    )


def select_maximum_area_view(
    input_root: Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    eligible = [
        view
        for view in manifest["views"]
        if not mask_touches_edge(resolve_asset(input_root, str(view["full_mask"])))
    ]
    if not eligible:
        raise RuntimeError(
            f"Every prepared SAM2 view is edge-clipped for {manifest['physical_berry_id']}"
        )
    return max(
        eligible,
        key=lambda view: (
            float(view["mask_area_px"]),
            float(view["detector_confidence"]),
            -int(view["frame_index"]),
        ),
    )


def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    measurements = {
        row["physical_berry_id"]: row
        for row in read_csv(Path(args.measurements_csv).resolve())
    }
    manifests = sorted((input_root / "berries").glob("*/manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"No berry manifests found under {input_root}")

    device = resolve_device(args.device)
    print(f"Loading Depth Pro on {device}", flush=True)
    model, transform = load_depth_pro_model(Path(args.checkpoint).resolve(), device)
    depth_dir = output_root / "sam2_max_area_depth_maps"
    preview_dir = output_root / "sam2_max_area_depth_previews"
    depth_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for index, manifest_path in enumerate(manifests, start=1):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        berry_id = str(manifest["physical_berry_id"])
        view = select_maximum_area_view(input_root, manifest)
        image_path = resolve_asset(input_root, str(view["full_image"]))
        mask_path = resolve_asset(input_root, str(view["full_mask"]))
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise RuntimeError(f"Could not load image or mask for {berry_id}")
        print(
            f"Depth Pro {index:02d}/{len(manifests):02d}: {berry_id}, "
            f"frame {view['frame_index']}",
            flush=True,
        )
        depth_m, focal_px = run_depth_pro_for_frame(image, model, transform)
        if mask.shape != depth_m.shape:
            mask = cv2.resize(
                mask,
                (depth_m.shape[1], depth_m.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        valid = (mask > 0) & np.isfinite(depth_m) & (depth_m > 0)
        values = depth_m[valid]
        if not values.size:
            raise RuntimeError(f"No valid masked Depth Pro pixels for {berry_id}")

        depth_path = depth_dir / f"{berry_id}_frame_{int(view['frame_index']):06d}.npy"
        preview_path = preview_dir / f"{berry_id}_frame_{int(view['frame_index']):06d}.png"
        np.save(depth_path, depth_m.astype(np.float32))
        cv2.imwrite(str(preview_path), depth_preview(depth_m))
        measurement = measurements[berry_id]
        rows.append(
            {
                "physical_berry_id": berry_id,
                "video_id": manifest["video_id"],
                "track_ids": ";".join(str(value) for value in manifest["track_ids"]),
                "selected_view_index": int(view["view_index"]),
                "selected_frame_index": int(view["frame_index"]),
                "selection_rule": "maximum_non_edge_clipped_sam2_mask_area_within_prepared_16_views",
                "sam2_mask_area_px": int(view["mask_area_px"]),
                "valid_masked_depth_pixel_count": int(values.size),
                "median_masked_depth_pro_m": float(np.median(values)),
                "mean_masked_depth_pro_m": float(np.mean(values)),
                "depth_pro_focal_length_px": "" if focal_px is None else focal_px,
                "recorded_weight_g": float(measurement["recorded_weight_g"]),
                "recorded_volume_ml": measurement.get("recorded_volume_ml", ""),
                "full_image": str(image_path),
                "full_mask": str(mask_path),
                "depth_map": str(depth_path),
                "depth_preview": str(preview_path),
            }
        )

    output_csv = output_root / "sam2_max_area_masked_depth_features.csv"
    write_rows(output_csv, rows)
    (output_root / "sam2_max_area_masked_depth_features.json").write_text(
        json.dumps(
            {
                "feature_status": "measured_berry_features_ready_for_in_sample_prototype",
                "physical_berry_count": len(rows),
                "view_pool": "up_to_16_prepared_views_per_physical_berry",
                "selection_rule": rows[0]["selection_rule"],
                "x_feature": "sam2_mask_area_px",
                "y_feature": "median_masked_depth_pro_m",
                "depth_model": "apple/ml-depth-pro",
                "features_csv": str(output_csv),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--measurements-csv", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    outputs = run(parse_args())
    print(f"Saved maximum-area SAM2 and Depth Pro features for {len(outputs)} berries")
