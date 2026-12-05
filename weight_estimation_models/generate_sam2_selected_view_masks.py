#!/usr/bin/env python3
"""Segment already-selected full-frame views independently with SAM2.

This is the view-first alternative to full-video SAM2 propagation. Each view
is prompted by that frame's expanded detector box. The prepared input package
is copied before masks and mask-derived crops are replaced, preserving the
source package for direct equivalence comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.sam2_track_masks import mask_bounds  # noqa: E402


MASK_METHOD = "sam2_image_per_selected_view_box_prompt_v1"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def expand_box(
    box: list[float], width: int, height: int, fraction: float
) -> np.ndarray:
    x1, y1, x2, y2 = (float(value) for value in box)
    pad_x = max(0.0, x2 - x1) * fraction
    pad_y = max(0.0, y2 - y1) * fraction
    return np.asarray(
        [
            max(0.0, x1 - pad_x),
            max(0.0, y1 - pad_y),
            min(float(width - 1), x2 + pad_x),
            min(float(height - 1), y2 + pad_y),
        ],
        dtype=np.float32,
    )


def touches_edge(mask: np.ndarray) -> bool:
    return bool(
        np.any(mask[0, :])
        or np.any(mask[-1, :])
        or np.any(mask[:, 0])
        or np.any(mask[:, -1])
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise RuntimeError("Run this command in the dedicated local SAM2 environment") from exc

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists():
        if any(output_root.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {output_root}")
        output_root.rmdir()
    shutil.copytree(input_root, output_root)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
    else:
        device = args.device

    predictor = SAM2ImagePredictor.from_pretrained(args.model_id, device=device)
    view_rows: list[dict[str, Any]] = []
    for manifest_path in sorted((output_root / "berries").glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        berry_id = str(manifest["physical_berry_id"])
        for view in manifest["views"]:
            image_path = output_root / str(view["full_image"])
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read selected view: {image_path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            height, width = image_bgr.shape[:2]
            prompt_box = expand_box(
                list(view["box_xyxy"]), width, height, args.box_expansion_fraction
            )
            with torch.inference_mode():
                predictor.set_image(image_rgb)
                masks, predicted_ious, _ = predictor.predict(
                    box=prompt_box,
                    multimask_output=False,
                    return_logits=False,
                )
            mask = np.asarray(masks[0], dtype=bool)
            bounds = mask_bounds(mask.astype(np.uint8) * 255)
            if bounds is None:
                raise RuntimeError(f"SAM2 returned an empty mask for {berry_id} view {view['view_index']}")
            left, top, right, bottom = bounds
            mask_u8 = mask.astype(np.uint8) * 255
            full_mask_path = output_root / str(view["full_mask"])
            if not cv2.imwrite(str(full_mask_path), mask_u8):
                raise RuntimeError(f"Could not write selected-view mask: {full_mask_path}")

            crop = image_bgr[top:bottom, left:right]
            crop_mask = mask_u8[top:bottom, left:right]
            context_left, context_top, context_right, context_bottom = (
                int(value) for value in view["context_box_xyxy"]
            )
            context_image = image_bgr[
                context_top:context_bottom, context_left:context_right
            ]
            context_mask = mask_u8[
                context_top:context_bottom, context_left:context_right
            ]
            for key, value in (
                ("crop_image", crop),
                ("crop_mask", crop_mask),
                ("context_image", context_image),
                ("context_mask", context_mask),
            ):
                path = output_root / str(view[key])
                if not cv2.imwrite(str(path), value):
                    raise RuntimeError(f"Could not rewrite mask-derived artifact: {path}")

            detector = view["box_xyxy"]
            dx1 = max(0, min(width, int(np.floor(float(detector[0])))))
            dy1 = max(0, min(height, int(np.floor(float(detector[1])))))
            dx2 = max(dx1, min(width, int(np.ceil(float(detector[2])))))
            dy2 = max(dy1, min(height, int(np.ceil(float(detector[3])))))
            area = int(mask.sum())
            overlap = int(mask[dy1:dy2, dx1:dx2].sum())
            view["mask_box_xyxy"] = [left, top, right, bottom]
            view["mask_area_px"] = area
            view["frame_edge_clipped"] = touches_edge(mask)
            view["sam2_mask_fraction_inside_detector_box"] = overlap / area
            view["sam2_predicted_iou"] = float(predicted_ious[0])
            view["sam2_prompt_box_xyxy"] = prompt_box.tolist()
            view_rows.append(
                {
                    "physical_berry_id": berry_id,
                    "view_index": int(view["view_index"]),
                    "frame_index": int(view["frame_index"]),
                    "track_id": int(view["track_id"]),
                    "mask_area_px": area,
                    "sam2_predicted_iou": float(predicted_ious[0]),
                    "frame_edge_clipped": touches_edge(mask),
                }
            )
            predictor.reset_predictor()
            print(
                f"SAM2 selected view {berry_id} {int(view['view_index']) + 1}/"
                f"{len(manifest['views'])}: frame {view['frame_index']}",
                flush=True,
            )
        manifest["mask_method"] = MASK_METHOD
        manifest["source_prepared_input_root"] = str(input_root)
        manifest["sam2_model_id"] = args.model_id
        manifest["sam2_device"] = device
        manifest["sam2_box_expansion_fraction"] = args.box_expansion_fraction
        write_json(manifest_path, manifest)

    dataset_manifest_path = output_root / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    dataset_manifest["mask_method"] = MASK_METHOD
    dataset_manifest["source_prepared_input_root"] = str(input_root)
    dataset_manifest["sam2_model_id"] = args.model_id
    dataset_manifest["sam2_device"] = device
    dataset_manifest["sam2_box_expansion_fraction"] = args.box_expansion_fraction
    write_json(dataset_manifest_path, dataset_manifest)
    write_json(
        output_root / "selected_view_sam2_run.json",
        {
            "status": "complete",
            "mask_method": MASK_METHOD,
            "source_prepared_input_root": str(input_root),
            "berry_count": len({row["physical_berry_id"] for row in view_rows}),
            "view_count": len(view_rows),
            "model_id": args.model_id,
            "device": device,
            "box_expansion_fraction": args.box_expansion_fraction,
            "views": view_rows,
        },
    )
    return {"berry_count": len({row["physical_berry_id"] for row in view_rows}), "view_count": len(view_rows)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model-id", default="facebook/sam2.1-hiera-large")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--box-expansion-fraction", type=float, default=0.10)
    return parser.parse_args()


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
