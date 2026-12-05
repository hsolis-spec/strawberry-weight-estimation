"""Normalize HDR video color before any model reads decoded frames.

The current production candidate models were trained with ordinary SDR-like
frames. HLG video must therefore be tone-mapped and converted from BT.2020 to
Rec.709 before detection, tracking, quality classification, or depth inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v"}
HLG_TRANSFER_CODE = 18
PQ_TRANSFER_CODE = 16
BT2020_PRIMARIES_CODE = 9
REC709_CODE = 1
AVCONVERT_PRESET = "PresetAppleM4V1080pHD"


@dataclass(frozen=True)
class VideoColorInfo:
    codec: str | None
    color_primaries_code: int | None
    transfer_function_code: int | None
    matrix_code: int | None
    full_range: bool | None
    color_atom_type: str | None
    is_hlg: bool
    is_rec709_sdr: bool


@dataclass(frozen=True)
class VideoGeometry:
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float


@dataclass(frozen=True)
class PreparedVideo:
    source_video: Path
    processing_video: Path
    manifest_path: Path
    action: str
    source_color: VideoColorInfo
    processing_color: VideoColorInfo
    source_geometry: VideoGeometry
    processing_geometry: VideoGeometry
    reused_existing_output: bool


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_codec(mapped: mmap.mmap) -> str | None:
    positions = []
    for codec in (b"hvc1", b"hev1", b"avc1", b"av01", b"vp09", b"mp4v"):
        position = mapped.find(codec)
        if position >= 0:
            positions.append((position, codec.decode("ascii")))
    return min(positions)[1] if positions else None


def _find_color_atom(
    mapped: mmap.mmap,
) -> tuple[int, int, int, bool | None, str] | None:
    candidates: list[tuple[int, bytes]] = []
    for atom_type in (b"nclx", b"nclc"):
        start = 0
        while True:
            position = mapped.find(atom_type, start)
            if position < 0:
                break
            candidates.append((position, atom_type))
            start = position + 4

    for position, atom_type in sorted(candidates):
        if position < 8 or mapped[position - 4 : position] != b"colr":
            continue
        box_size = struct.unpack(">I", mapped[position - 8 : position - 4])[0]
        minimum_size = 19 if atom_type == b"nclx" else 18
        if box_size < minimum_size or position + 10 > len(mapped):
            continue
        values = mapped[position + 4 : position + 10]
        primaries, transfer, matrix = struct.unpack(">HHH", values)
        if atom_type == b"nclx":
            if position + 11 > len(mapped):
                continue
            full_range: bool | None = bool(mapped[position + 10] & 0x80)
        else:
            # The older nclc atom does not carry an explicit range flag.
            full_range = None
        return primaries, transfer, matrix, full_range, atom_type.decode("ascii")
    return None


def inspect_video_color(path: Path) -> VideoColorInfo:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as handle:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            codec = _find_codec(mapped)
            color_atom = _find_color_atom(mapped)

    if color_atom is None:
        primaries = transfer = matrix = None
        full_range = None
        atom_type = None
    else:
        primaries, transfer, matrix, full_range, atom_type = color_atom
    return VideoColorInfo(
        codec=codec,
        color_primaries_code=primaries,
        transfer_function_code=transfer,
        matrix_code=matrix,
        full_range=full_range,
        color_atom_type=atom_type,
        is_hlg=transfer == HLG_TRANSFER_CODE,
        is_rec709_sdr=(primaries, transfer, matrix) == (REC709_CODE,) * 3,
    )


def read_video_geometry(path: Path) -> VideoGeometry:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not decode video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    duration = frame_count / fps if fps else 0.0
    return VideoGeometry(
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration_seconds=duration,
    )


def _validate_conversion(source: VideoGeometry, output: VideoGeometry) -> None:
    if (source.width, source.height) != (output.width, output.height):
        raise RuntimeError(
            "HLG conversion changed frame dimensions: "
            f"{source.width}x{source.height} -> {output.width}x{output.height}"
        )
    if source.frame_count != output.frame_count:
        raise RuntimeError(
            f"HLG conversion changed frame count: {source.frame_count} -> {output.frame_count}"
        )
    if source.fps and abs(source.fps - output.fps) > 0.01:
        raise RuntimeError(f"HLG conversion changed FPS: {source.fps} -> {output.fps}")
    duration_tolerance = max(0.1, 2.0 / source.fps) if source.fps else 0.1
    if abs(source.duration_seconds - output.duration_seconds) > duration_tolerance:
        raise RuntimeError(
            "HLG conversion changed duration: "
            f"{source.duration_seconds:.6f} -> {output.duration_seconds:.6f} seconds"
        )


def _macos_version() -> str | None:
    try:
        result = subprocess.run(
            ["sw_vers", "-productVersion"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _manifest_payload(
    source: Path,
    processing: Path,
    action: str,
    source_color: VideoColorInfo,
    processing_color: VideoColorInfo,
    source_geometry: VideoGeometry,
    processing_geometry: VideoGeometry,
    source_hash: str,
    processing_hash: str,
    reused: bool,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_video": str(source),
        "source_sha256": source_hash,
        "processing_video": str(processing),
        "processing_sha256": processing_hash,
        "action": action,
        "source_color": asdict(source_color),
        "processing_color": asdict(processing_color),
        "source_geometry": asdict(source_geometry),
        "processing_geometry": asdict(processing_geometry),
        "conversion": {
            "tool": "Apple AVFoundation avconvert" if action == "hlg_to_rec709_sdr" else None,
            "preset": AVCONVERT_PRESET if action == "hlg_to_rec709_sdr" else None,
            "macos_version": _macos_version(),
            "reused_existing_output": reused,
        },
        "production_status": "requires_preproduction_quality_gate",
    }


def prepare_video_for_inference(
    source_video: Path,
    output_root: Path,
    *,
    force: bool = False,
    avconvert_path: str = "avconvert",
) -> PreparedVideo:
    source = source_video.expanduser().resolve()
    if source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension: {source.suffix}")
    source_color = inspect_video_color(source)
    source_geometry = read_video_geometry(source)
    source_hash = sha256(source)
    video_dir = output_root.expanduser().resolve() / source.stem
    video_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = video_dir / "video_ingestion_manifest.json"

    if source_color.transfer_function_code == PQ_TRANSFER_CODE:
        raise RuntimeError(
            "PQ HDR input is not supported by the validated HLG conversion path. "
            "Do not send this video to model inference without a separate color conversion."
        )

    if not source_color.is_hlg:
        action = "rec709_sdr_passthrough" if source_color.is_rec709_sdr else "metadata_passthrough"
        payload = _manifest_payload(
            source,
            source,
            action,
            source_color,
            source_color,
            source_geometry,
            source_geometry,
            source_hash,
            source_hash,
            False,
        )
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return PreparedVideo(
            source_video=source,
            processing_video=source,
            manifest_path=manifest_path,
            action=action,
            source_color=source_color,
            processing_color=source_color,
            source_geometry=source_geometry,
            processing_geometry=source_geometry,
            reused_existing_output=False,
        )

    converter = shutil.which(avconvert_path)
    if converter is None:
        raise RuntimeError(
            "HLG input detected, but Apple's avconvert is unavailable. "
            "Stop inference and run this workflow on macOS or add a separately validated converter."
        )

    output_path = video_dir / f"{source.stem}_rec709_sdr.m4v"
    reused = False
    if output_path.exists() and manifest_path.exists() and not force:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        reusable = (
            previous.get("source_sha256") == source_hash
            and previous.get("processing_video") == str(output_path)
            and previous.get("conversion", {}).get("preset") == AVCONVERT_PRESET
            and previous.get("processing_sha256") == sha256(output_path)
        )
        if reusable:
            reused = True
        else:
            raise RuntimeError(
                f"Existing color-normalized output does not match its manifest: {output_path}. "
                "Review it, then rerun with force=True to replace it."
            )

    if not reused:
        with tempfile.NamedTemporaryFile(
            prefix=f".{source.stem}_", suffix=".m4v", dir=video_dir, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
        temporary_path.unlink(missing_ok=True)
        command = [
            converter,
            "--source",
            str(source),
            "--preset",
            AVCONVERT_PRESET,
            "--output",
            str(temporary_path),
            "--replace",
        ]
        try:
            subprocess.run(command, check=True)
            os.replace(temporary_path, output_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    output_color = inspect_video_color(output_path)
    if not output_color.is_rec709_sdr:
        raise RuntimeError(
            "HLG conversion output is not tagged Rec.709 SDR: "
            f"{asdict(output_color)}"
        )
    output_geometry = read_video_geometry(output_path)
    _validate_conversion(source_geometry, output_geometry)
    output_hash = sha256(output_path)
    payload = _manifest_payload(
        source,
        output_path,
        "hlg_to_rec709_sdr",
        source_color,
        output_color,
        source_geometry,
        output_geometry,
        source_hash,
        output_hash,
        reused,
    )
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return PreparedVideo(
        source_video=source,
        processing_video=output_path,
        manifest_path=manifest_path,
        action="hlg_to_rec709_sdr",
        source_color=source_color,
        processing_color=output_color,
        source_geometry=source_geometry,
        processing_geometry=output_geometry,
        reused_existing_output=reused,
    )


def write_ingestion_index(results: list[PreparedVideo], path: Path) -> None:
    rows = [
        {
            "source_video": str(result.source_video),
            "processing_video": str(result.processing_video),
            "manifest_path": str(result.manifest_path),
            "action": result.action,
            "reused_existing_output": result.reused_existing_output,
        }
        for result in results
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize video color for model inference.")
    parser.add_argument("video", nargs="+", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("runs/video_ingestion"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()

    if args.inspect_only:
        records = []
        for video in args.video:
            records.append(
                {
                    "video": str(video.expanduser().resolve()),
                    "color": asdict(inspect_video_color(video)),
                    "geometry": asdict(read_video_geometry(video)),
                }
            )
        print(json.dumps(records, indent=2))
        return

    results = [
        prepare_video_for_inference(video, args.output_root, force=args.force)
        for video in args.video
    ]
    index_path = args.output_root.expanduser().resolve() / "video_ingestion_index.json"
    write_ingestion_index(results, index_path)
    print(f"Prepared {len(results)} video(s); index: {index_path}")


if __name__ == "__main__":
    main()
