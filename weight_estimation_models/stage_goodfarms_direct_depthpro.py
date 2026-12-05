#!/usr/bin/env python3
"""Stage the ten maximum-area SAM2 views for GoodFarms Depth Pro inference."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

from weight_estimation_models.extract_sam2_max_area_depth_features import (
    resolve_asset,
    select_maximum_area_view,
)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Output must be empty: {output_root}")
    views_root = output_root / "views"
    views_root.mkdir(parents=True)

    manifest_paths = sorted((input_root / "berries").glob("*/manifest.json"))
    if len(manifest_paths) != args.expected_berry_count:
        raise RuntimeError(
            f"Expected {args.expected_berry_count} berry manifests, found {len(manifest_paths)}"
        )

    rows: list[dict[str, Any]] = []
    for manifest_path in manifest_paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        berry_id = str(manifest["physical_berry_id"])
        view = select_maximum_area_view(input_root, manifest)
        image_source = resolve_asset(input_root, str(view["full_image"]))
        mask_source = resolve_asset(input_root, str(view["full_mask"]))
        image_name = f"{berry_id}_frame_{int(view['frame_index']):06d}{image_source.suffix.lower()}"
        mask_name = f"{berry_id}_frame_{int(view['frame_index']):06d}_mask.png"
        image_target = views_root / image_name
        mask_target = views_root / mask_name
        shutil.copy2(image_source, image_target)
        shutil.copy2(mask_source, mask_target)
        rows.append(
            {
                "physical_berry_id": berry_id,
                "video_id": manifest["video_id"],
                "track_ids": ";".join(str(value) for value in manifest["track_ids"]),
                "selected_view_index": int(view["view_index"]),
                "selected_frame_index": int(view["frame_index"]),
                "selection_rule": "maximum_non_edge_clipped_sam2_mask_area_within_prepared_16_views",
                "sam2_mask_area_px": int(view["mask_area_px"]),
                "detector_confidence": float(view["detector_confidence"]),
                "image_path": str(image_target.relative_to(output_root)),
                "mask_path": str(mask_target.relative_to(output_root)),
            }
        )

    write_csv(output_root / "selected_views.csv", rows)
    result = {
        "status": "ready_for_depth_pro",
        "berry_count": len(rows),
        "input_root": str(input_root),
        "selection_rule": rows[0]["selection_rule"],
        "selected_views_csv": str(output_root / "selected_views.csv"),
        "depth_maps_requested": False,
    }
    (output_root / "staging_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--expected-berry-count", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
