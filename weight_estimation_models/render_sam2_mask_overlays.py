"""Render audit videos for SAM2 masks without changing model inputs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.multiview_reconstruction.prepare_inputs import (  # noqa: E402
    load_source_config,
)
from weight_estimation_models.sam2_track_masks import Sam2MaskStore, mask_bounds  # noqa: E402


def track_color(track_id: int) -> tuple[int, int, int]:
    hue = int((track_id * 47) % 180)
    hsv = np.uint8([[[hue, 210, 245]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def render(args: argparse.Namespace) -> dict[str, Any]:
    source_config = Path(args.source_config).resolve()
    _, sources = load_source_config(source_config)
    store = Sam2MaskStore(Path(args.mask_manifest).resolve())
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    by_video_frame: dict[str, dict[int, list[Any]]] = defaultdict(lambda: defaultdict(list))
    for observation in store.observations():
        if observation.mask_status == "ok":
            by_video_frame[observation.video_id][observation.frame_index].append(observation)

    summaries: list[dict[str, Any]] = []
    for source in sources:
        video_id = str(source["video_id"])
        capture = cv2.VideoCapture(str(source["video"]))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {source['video']}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        output = output_root / f"{video_id}_SAM2_mask_audit.mp4"
        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create video: {output}")
        frame_index = 0
        rendered_masks = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                for observation in by_video_frame.get(video_id, {}).get(frame_index, []):
                    mask, _ = store.load(
                        video_id,
                        observation.track_id,
                        frame_index,
                        expected_shape=(height, width),
                    )
                    active = mask > 0
                    color = track_color(observation.track_id)
                    overlay_color = np.asarray(color, dtype=np.float32)
                    frame[active] = np.clip(
                        frame[active].astype(np.float32) * (1.0 - args.alpha)
                        + overlay_color * args.alpha,
                        0,
                        255,
                    ).astype(np.uint8)
                    contours, _ = cv2.findContours(
                        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(frame, contours, -1, color, 2, cv2.LINE_AA)
                    bounds = mask_bounds(mask)
                    if bounds:
                        left, top, _, _ = bounds
                        cv2.putText(
                            frame,
                            f"ID{observation.track_id}",
                            (left, max(18, top - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                    rendered_masks += 1
                writer.write(frame)
                frame_index += 1
        finally:
            capture.release()
            writer.release()
        summaries.append(
            {
                "video_id": video_id,
                "output": str(output),
                "frame_count": frame_index,
                "rendered_mask_observation_count": rendered_masks,
            }
        )
    summary = {
        "source_config": str(source_config),
        "mask_manifest": str(Path(args.mask_manifest).resolve()),
        "alpha": args.alpha,
        "note": "audit rendering only; model inputs were not modified",
        "videos": summaries,
    }
    (output_root / "render_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--mask-manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--alpha", type=float, default=0.4)
    args = parser.parse_args()
    if not 0 < args.alpha <= 1:
        parser.error("--alpha must satisfy 0 < alpha <= 1")
    return args


if __name__ == "__main__":
    print(json.dumps(render(parse_args()), indent=2))
