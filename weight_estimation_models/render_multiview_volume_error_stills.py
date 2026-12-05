"""Render representative SAM2 views with pipeline-level volume errors."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT
    / "reports/sam2_vggt_reconstruction_oct28/prepared_inputs_16views"
)
DEFAULT_MEASUREMENTS = (
    PROJECT_ROOT
    / "reports/new_weight_collection_tracking_hlg_to_sdr_oct13"
    / "recorded_weight_volume_matches/physical_berry_measurements.csv"
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve_asset(input_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else input_root / path


def mask_touches_frame_edge(mask_path: Path) -> bool:
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    if not mask.any():
        return True
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def select_representative_view(input_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    eligible = [
        view
        for view in manifest["views"]
        if not mask_touches_frame_edge(resolve_asset(input_root, str(view["full_mask"])))
    ]
    if not eligible:
        raise RuntimeError(f"Every prepared view is edge-clipped for {manifest['physical_berry_id']}")
    median_area = float(np.median([float(view["mask_area_px"]) for view in eligible]))
    return min(
        eligible,
        key=lambda view: (
            abs(float(view["mask_area_px"]) - median_area),
            -float(view["detector_confidence"]),
            int(view["frame_index"]),
        ),
    )


def draw_context_box(context_path: Path, box_xyxy: list[float], context_xyxy: list[int]) -> Image.Image:
    image = Image.open(context_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    left = int(round(box_xyxy[0] - context_xyxy[0]))
    top = int(round(box_xyxy[1] - context_xyxy[1]))
    right = int(round(box_xyxy[2] - context_xyxy[0]))
    bottom = int(round(box_xyxy[3] - context_xyxy[1]))
    width = max(3, round(max(image.size) * 0.018))
    draw.rectangle((left, top, right, bottom), outline=(255, 230, 0), width=width)
    return image


def sam2_overlay(crop_path: Path, mask_path: Path) -> Image.Image:
    crop = np.asarray(Image.open(crop_path).convert("RGB"), dtype=np.float32)
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    if mask.shape != crop.shape[:2]:
        mask_image = Image.fromarray((mask * 255).astype(np.uint8)).resize(
            (crop.shape[1], crop.shape[0]), Image.Resampling.NEAREST
        )
        mask = np.asarray(mask_image) > 0
    green = np.zeros_like(crop)
    green[..., 1] = 255
    crop[mask] = 0.58 * crop[mask] + 0.42 * green[mask]
    return Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))


def render_panel(
    output: Path,
    berry_id: str,
    track_ids: str,
    pipeline_label: str,
    view: dict[str, Any],
    input_root: Path,
    measured_volume: float | None,
    predicted_volume: float,
    include_mask: bool,
    include_caption: bool,
) -> None:
    context = draw_context_box(
        resolve_asset(input_root, str(view["context_image"])),
        [float(value) for value in view["box_xyxy"]],
        [int(value) for value in view["context_box_xyxy"]],
    )
    crop_path = resolve_asset(input_root, str(view["crop_image"]))
    crop = Image.open(crop_path).convert("RGB")
    images: list[Image.Image] = [context, crop]
    titles = ["Video context and YOLO box", "Representative berry crop"]
    overlay: Image.Image | None = None
    if include_mask:
        mask_path = resolve_asset(input_root, str(view["crop_mask"]))
        overlay = sam2_overlay(crop_path, mask_path)
        images.append(overlay)
        titles.append("SAM2 mask")

    figure, axes = plt.subplots(
        1,
        len(images),
        figsize=(13.5, 5.2),
        squeeze=False,
    )
    figure.suptitle(berry_id, fontsize=17, fontweight="bold", y=0.98)
    for axis, image, title in zip(
        axes[0],
        images,
        titles,
    ):
        axis.imshow(image)
        axis.set_title(title, fontsize=12)
        axis.axis("off")

    frame_index = int(view["frame_index"])
    if measured_volume is None:
        measurement_text = (
            f"{pipeline_label} | Tracks {track_ids} | frame {frame_index} | "
            f"predicted {predicted_volume:.2f} mL | error unavailable (volume not measured)"
        )
    else:
        error = predicted_volume - measured_volume
        measurement_text = (
            f"{pipeline_label} | Tracks {track_ids} | frame {frame_index} | "
            f"measured {measured_volume:.2f} mL | predicted {predicted_volume:.2f} mL | "
            f"signed error {error:+.2f} mL | absolute error {abs(error):.2f} mL"
        )
    if include_caption:
        figure.text(0.5, 0.035, measurement_text, ha="center", fontsize=10.5)
    figure.tight_layout(rect=(0, 0.08 if include_caption else 0, 1, 0.94))
    figure.savefig(output, dpi=150, facecolor="white")
    plt.close(figure)
    crop.close()
    context.close()
    if overlay is not None:
        overlay.close()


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
            sheet.paste(image, ((index % columns) * thumbnail_width, (index // columns) * cell_height))
        sheet.save(output, quality=95)
    finally:
        for image in loaded:
            image.close()


def parse_vector(raw: Any) -> list[Any]:
    return list(raw) if isinstance(raw, list) else list(ast.literal_eval(str(raw)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--measurements-csv", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pipeline-label", required=True)
    parser.add_argument(
        "--omit-mask",
        action="store_true",
        help="Render only video context and the representative berry crop.",
    )
    parser.add_argument(
        "--omit-caption",
        action="store_true",
        help="Do not render the measurement and prediction caption.",
    )
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    predictions = {row["physical_berry_id"]: row for row in read_csv(args.predictions_csv.resolve())}
    measurements = {row["physical_berry_id"]: row for row in read_csv(args.measurements_csv.resolve())}

    rendered: list[Path] = []
    audit_rows: list[dict[str, Any]] = []
    for berry_id in sorted(measurements):
        manifest_path = input_root / "berries" / berry_id / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        view = select_representative_view(input_root, manifest)
        view["box_xyxy"] = parse_vector(view["box_xyxy"])
        view["context_box_xyxy"] = parse_vector(view["context_box_xyxy"])
        prediction = predictions[berry_id]
        predicted_raw = prediction.get("predicted_volume_ml") or prediction.get(
            "fitted_volume_ml"
        )
        if not predicted_raw:
            raise KeyError(
                f"No predicted_volume_ml or fitted_volume_ml for {berry_id}"
            )
        predicted_volume = float(predicted_raw)
        measured_raw = measurements[berry_id].get("recorded_volume_ml", "")
        measured_volume = float(measured_raw) if measured_raw else None
        image_path = output / f"{berry_id}_error_still.png"
        render_panel(
            image_path,
            berry_id,
            measurements[berry_id]["track_ids"],
            args.pipeline_label,
            view,
            input_root,
            measured_volume,
            predicted_volume,
            include_mask=not args.omit_mask,
            include_caption=not args.omit_caption,
        )
        rendered.append(image_path)
        audit_rows.append(
            {
                "physical_berry_id": berry_id,
                "representative_frame_index": int(view["frame_index"]),
                "representative_track_id": int(view["track_id"]),
                "selection_rule": "nonclipped_mask_area_closest_to_16view_median",
                "measured_volume_ml": "" if measured_volume is None else measured_volume,
                "predicted_volume_ml": predicted_volume,
                "signed_error_ml": "" if measured_volume is None else predicted_volume - measured_volume,
                "absolute_error_ml": "" if measured_volume is None else abs(predicted_volume - measured_volume),
                "image_path": str(image_path),
            }
        )

    write_csv(output / "error_still_manifest.csv", audit_rows)
    create_contact_sheet(rendered, output / "all_berries_error_stills_contact_sheet.jpg")
    print(f"Rendered {len(rendered)} berry stills and one contact sheet in {output}")


if __name__ == "__main__":
    main()
