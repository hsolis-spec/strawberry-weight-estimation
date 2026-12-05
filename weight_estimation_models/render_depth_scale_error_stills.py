"""Render representative berry stills with calibrated track-level volume error."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.run_deterministic_slice_weight_pipeline import (  # noqa: E402
    mask_for_track_box,
)


DATA_ROOT = PROJECT_ROOT / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
CALIBRATION_ROOT = PROJECT_ROOT / "reports/deterministic_slice_depth_scale_calibration_oct27"
GEOMETRY_CSV = (
    PROJECT_ROOT
    / "reports/deterministic_slice_calibration_oct21_full_recompute"
    / "per_observation_geometry_variants.csv"
)
MEASUREMENTS_CSV = DATA_ROOT / "recorded_weight_volume_matches/physical_berry_measurements.csv"
VIDEO_INPUTS = {
    "PXL_20261002_233318021": {
        "video": DATA_ROOT
        / "PXL_20261002_233318021/PXL_20261002_233318021_HLG_to_SDR.m4v",
        "tracks": DATA_ROOT / "PXL_20261002_233318021/raw_botsort_tracked_boxes.csv",
    },
    "PXL_20261002_234559551": {
        "video": DATA_ROOT
        / "PXL_20261002_234559551/PXL_20261002_234559551_HLG_to_SDR.m4v",
        "tracks": DATA_ROOT / "PXL_20261002_234559551/raw_botsort_tracked_boxes.csv",
    },
}
DEFAULT_OUTPUT = CALIBRATION_ROOT / "l1_winner_error_stills"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def track_lookup() -> dict[tuple[str, int, int], dict[str, str]]:
    output: dict[tuple[str, int, int], dict[str, str]] = {}
    for video_id, paths in VIDEO_INPUTS.items():
        for row in read_csv(paths["tracks"]):
            key = (video_id, int(row["track_id"]), int(row["frame_index"]))
            output[key] = row
    return output


def read_frame(video: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index} from {video}")
    return frame


def padded_context(
    frame: np.ndarray, left: int, top: int, right: int, bottom: int
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = frame.shape[:2]
    box_width = right - left
    box_height = bottom - top
    padding = int(round(max(box_width, box_height) * 0.75))
    context_left = max(0, left - padding)
    context_top = max(0, top - padding)
    context_right = min(width, right + padding)
    context_bottom = min(height, bottom + padding)
    context = frame[context_top:context_bottom, context_left:context_right].copy()
    relative_box = (
        left - context_left,
        top - context_top,
        right - context_left,
        bottom - context_top,
    )
    return context, relative_box


def render_panel(
    output: Path,
    berry_id: str,
    track_ids: str,
    frame_index: int,
    track_row: dict[str, str],
    frame_bgr: np.ndarray,
    measured_volume: float | None,
    predicted_volume: float,
) -> None:
    mask, (left, top, right, bottom) = mask_for_track_box(frame_bgr, track_row)
    crop_bgr = frame_bgr[top:bottom, left:right]
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

    context_bgr, relative_box = padded_context(frame_bgr, left, top, right, bottom)
    x1, y1, x2, y2 = relative_box
    cv2.rectangle(context_bgr, (x1, y1), (x2, y2), (0, 235, 255), 3)
    context_rgb = cv2.cvtColor(context_bgr, cv2.COLOR_BGR2RGB)

    overlay = crop_rgb.astype(np.float32)
    green = np.zeros_like(overlay)
    green[..., 1] = 255
    foreground = mask > 0
    overlay[foreground] = 0.58 * overlay[foreground] + 0.42 * green[foreground]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 5.2))
    figure.suptitle(berry_id, fontsize=17, fontweight="bold", y=0.98)
    for axis, image, title in zip(
        axes,
        (context_rgb, crop_rgb, overlay),
        ("Video context and YOLO box", "Representative berry crop", "Red-contour mask"),
    ):
        axis.imshow(image)
        axis.set_title(title, fontsize=12)
        axis.axis("off")

    if measured_volume is None:
        measurement_text = (
            f"Tracks {track_ids} | frame {frame_index} | predicted {predicted_volume:.2f} mL | "
            "error unavailable (volume not measured)"
        )
    else:
        error = predicted_volume - measured_volume
        measurement_text = (
            f"Tracks {track_ids} | frame {frame_index} | measured {measured_volume:.2f} mL | "
            f"predicted {predicted_volume:.2f} mL | signed error {error:+.2f} mL | "
            f"absolute error {abs(error):.2f} mL"
        )
    figure.text(0.5, 0.035, measurement_text, ha="center", fontsize=11)
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    figure.savefig(output, dpi=150, facecolor="white")
    plt.close(figure)


def create_contact_sheet(images: list[Path], output: Path) -> None:
    loaded = [Image.open(path).convert("RGB") for path in images]
    try:
        thumbnail_width = 900
        thumbnails: list[Image.Image] = []
        for image in loaded:
            height = round(image.height * thumbnail_width / image.width)
            thumbnails.append(image.resize((thumbnail_width, height), Image.Resampling.LANCZOS))
        columns = 2
        rows = (len(thumbnails) + columns - 1) // columns
        cell_height = max(image.height for image in thumbnails)
        sheet = Image.new("RGB", (columns * thumbnail_width, rows * cell_height), "white")
        for index, image in enumerate(thumbnails):
            x = (index % columns) * thumbnail_width
            y = (index // columns) * cell_height
            sheet.paste(image, (x, y))
        sheet.save(output, quality=95)
    finally:
        for image in loaded:
            image.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(CALIBRATION_ROOT / "candidate_volume_metrics_ranked.csv")
    winner = candidates.loc[candidates["volume_ml_mae"].idxmin()]
    slice_width = float(winner["slice_width_px"])
    depth_statistic = str(winner["depth_statistic"])
    alpha = float(winner["hidden_thickness_ratio_alpha"])
    depth_multiplier = float(winner["depth_multiplier"])

    geometry = pd.read_csv(GEOMETRY_CSV)
    geometry = geometry[
        np.isclose(geometry["slice_width_px"], slice_width)
        & (geometry["depth_statistic"] == depth_statistic)
        & (geometry["slice_integration_status"] == "ok")
    ].copy()
    measurements = pd.read_csv(MEASUREMENTS_CSV).set_index("physical_berry_id")
    tracks = track_lookup()

    manifest_rows: list[dict[str, Any]] = []
    rendered: list[Path] = []
    for berry_id in sorted(measurements.index):
        berry_geometry = geometry[geometry["physical_berry_id"] == berry_id].copy()
        if berry_geometry.empty:
            raise RuntimeError(f"No geometry for {berry_id}")
        median_coefficient = float(berry_geometry["unit_alpha_volume_cm3"].median())
        berry_geometry["distance_to_median"] = (
            berry_geometry["unit_alpha_volume_cm3"] - median_coefficient
        ).abs()
        representative = berry_geometry.sort_values(
            ["distance_to_median", "confidence"], ascending=[True, False]
        ).iloc[0]

        video_id = str(representative["video_id"])
        track_id = int(representative["track_id"])
        frame_index = int(representative["frame_index"])
        track_row = tracks[(video_id, track_id, frame_index)]
        frame = read_frame(VIDEO_INPUTS[video_id]["video"], frame_index)
        predicted_volume = median_coefficient * alpha * depth_multiplier**3
        measured_raw = measurements.loc[berry_id, "recorded_volume_ml"]
        measured_volume = None if pd.isna(measured_raw) else float(measured_raw)

        image_path = output / f"{berry_id}_error_still.png"
        render_panel(
            image_path,
            berry_id,
            str(measurements.loc[berry_id, "track_ids"]),
            frame_index,
            track_row,
            frame,
            measured_volume,
            predicted_volume,
        )
        rendered.append(image_path)
        manifest_rows.append(
            {
                "physical_berry_id": berry_id,
                "video_id": video_id,
                "representative_track_id": track_id,
                "representative_frame_index": frame_index,
                "selection_rule": "frame_coefficient_closest_to_track_median",
                "measured_volume_ml": "" if measured_volume is None else measured_volume,
                "predicted_volume_ml": predicted_volume,
                "signed_error_ml": (
                    "" if measured_volume is None else predicted_volume - measured_volume
                ),
                "absolute_error_ml": (
                    "" if measured_volume is None else abs(predicted_volume - measured_volume)
                ),
                "image_path": str(image_path),
            }
        )

    write_csv(output / "error_still_manifest.csv", manifest_rows)
    create_contact_sheet(rendered, output / "all_berries_error_stills_contact_sheet.jpg")
    print(f"Rendered {len(rendered)} berry stills and one contact sheet in {output}")


if __name__ == "__main__":
    main()
