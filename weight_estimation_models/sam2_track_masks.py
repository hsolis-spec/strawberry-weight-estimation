"""Read and validate full-frame SAM2 masks keyed by video, track, and frame."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


SAM2_MASK_METHOD = "sam2_video_box_prompt_v1"
SAM2_MASK_SCHEMA_VERSION = "strawberry_sam2_track_masks_v1"
REQUIRED_COLUMNS = {
    "video_id",
    "track_id",
    "frame_index",
    "mask_status",
    "mask_path",
}
MASK_BOUND_COLUMNS = ("mask_x1", "mask_y1", "mask_x2", "mask_y2")


@dataclass(frozen=True)
class MaskObservation:
    video_id: str
    track_id: int
    frame_index: int
    mask_status: str
    mask_path: Path | None
    metadata: dict[str, str]


def mask_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return an exclusive xyxy box around nonzero pixels, or None if empty."""

    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mask_metadata_touches_frame_edge(
    metadata: dict[str, str],
    frame_width: int,
    frame_height: int,
    margin_px: int = 0,
) -> bool:
    """Return whether a manifest mask reaches the image boundary or margin."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame dimensions must be positive")
    if margin_px < 0:
        raise ValueError("margin_px cannot be negative")
    missing = [key for key in MASK_BOUND_COLUMNS if not str(metadata.get(key, "")).strip()]
    if missing:
        raise ValueError(f"SAM2 mask metadata is missing bounds: {missing}")
    left, top, right, bottom = (
        int(float(metadata[key])) for key in MASK_BOUND_COLUMNS
    )
    return (
        left <= margin_px
        or top <= margin_px
        or right >= frame_width - margin_px
        or bottom >= frame_height - margin_px
    )


class Sam2MaskStore:
    """Indexed SAM2 mask manifest with strict coverage and geometry checks."""

    def __init__(self, manifest_csv: Path):
        self.manifest_csv = Path(manifest_csv).resolve()
        self.root = self.manifest_csv.parent
        with self.manifest_csv.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"SAM2 mask manifest is missing columns: {sorted(missing)}"
                )
            rows = list(reader)
        self._observations: dict[tuple[str, int, int], MaskObservation] = {}
        for row in rows:
            key = (str(row["video_id"]), int(row["track_id"]), int(row["frame_index"]))
            if key in self._observations:
                raise ValueError(f"Duplicate SAM2 mask manifest key: {key}")
            raw_path = str(row.get("mask_path", "")).strip()
            path = None
            if raw_path:
                candidate = Path(raw_path)
                path = candidate if candidate.is_absolute() else (self.root / candidate)
                path = path.resolve()
            self._observations[key] = MaskObservation(
                video_id=key[0],
                track_id=key[1],
                frame_index=key[2],
                mask_status=str(row["mask_status"]),
                mask_path=path,
                metadata=dict(row),
            )

    def observation(self, video_id: str, track_id: int, frame_index: int) -> MaskObservation:
        key = (str(video_id), int(track_id), int(frame_index))
        try:
            return self._observations[key]
        except KeyError as exc:
            raise KeyError(f"No SAM2 mask manifest row for {key}") from exc

    def observations(self) -> list[MaskObservation]:
        return list(self._observations.values())

    def load(
        self,
        video_id: str,
        track_id: int,
        frame_index: int,
        *,
        expected_shape: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, MaskObservation]:
        observation = self.observation(video_id, track_id, frame_index)
        if observation.mask_status != "ok":
            raise ValueError(
                "SAM2 mask is not usable for "
                f"{(video_id, track_id, frame_index)}: {observation.mask_status}"
            )
        if observation.mask_path is None or not observation.mask_path.is_file():
            raise FileNotFoundError(
                f"SAM2 mask file is missing for {(video_id, track_id, frame_index)}: "
                f"{observation.mask_path}"
            )
        mask = cv2.imread(str(observation.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"OpenCV could not read SAM2 mask: {observation.mask_path}")
        mask = (mask > 0).astype(np.uint8) * 255
        if expected_shape is not None and mask.shape != expected_shape:
            raise ValueError(
                f"SAM2 mask shape {mask.shape} does not match frame {expected_shape}: "
                f"{observation.mask_path}"
            )
        if mask_bounds(mask) is None:
            raise ValueError(f"SAM2 mask is empty: {observation.mask_path}")
        return mask, observation

    def validate_coverage(self, rows: Iterable[dict[str, Any]]) -> None:
        failures: list[str] = []
        for row in rows:
            key = (
                str(row.get("video_id", "")),
                int(row["track_id"]),
                int(row["frame_index"]),
            )
            observation = self._observations.get(key)
            if observation is None:
                failures.append(f"missing row {key}")
            elif observation.mask_status != "ok":
                failures.append(f"{key} status={observation.mask_status}")
            elif observation.mask_path is None or not observation.mask_path.is_file():
                failures.append(f"missing file {key}")
        if failures:
            preview = "; ".join(failures[:10])
            suffix = "" if len(failures) <= 10 else f"; plus {len(failures) - 10} more"
            raise ValueError(f"SAM2 mask coverage check failed: {preview}{suffix}")
