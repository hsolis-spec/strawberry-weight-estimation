"""Shared metadata structures for depth and weight-estimation experiments.

Depth Anything and similar monocular depth estimators usually produce relative
depth. These dataclasses make that explicit and keep calibration separate from
raw depth maps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json


@dataclass
class FrameDepthMetadata:
    frame_path: str
    frame_index: int
    timestamp_seconds: float | None = None
    relative_depth_path: str | None = None
    metric_depth_path: str | None = None
    depth_model_name: str | None = None
    focallength_px: float | None = None
    depth_units: str | None = None
    notes: str | None = None


@dataclass
class CalibrationMetadata:
    calibration_method: str
    meters_per_pixel_at_reference: float | None = None
    reference_depth_value: float | None = None
    known_reference_length_m: float | None = None
    reference_pixel_length: float | None = None
    assumed_density_g_per_cm3: float = 1.14643
    assumed_density_uncertainty_g_per_cm3: float | None = 0.031577
    notes: str | None = None


def save_json(data: Any, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(data, "__dataclass_fields__"):
        payload = asdict(data)
    elif isinstance(data, list):
        payload = [asdict(item) if hasattr(item, "__dataclass_fields__") else item for item in data]
    else:
        payload = data
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
