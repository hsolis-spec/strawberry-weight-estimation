"""Generate full-frame SAM2 masks for measured YOLOv8 + BoT-SORT tracks.

Each BoT-SORT track fragment is segmented independently. The highest-confidence
detection supplies one expanded box prompt, SAM2 propagates forward and backward
inside that fragment's temporal span, and masks are retained only on frames where
the tracker emitted that ID. Diagnostics are recorded but do not silently remove
or alter masks.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Iterator

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from weight_estimation_models.sam2_track_masks import (  # noqa: E402
    SAM2_MASK_METHOD,
    SAM2_MASK_SCHEMA_VERSION,
    mask_bounds,
)


REQUIRED_MAPPING = {"video_id", "track_id"}
REQUIRED_TRACKS = {
    "video_id",
    "frame_index",
    "track_id",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
}


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def track_checkpoint_path(output_root: Path, video_id: str, track_id: int) -> Path:
    return output_root / "checkpoints" / video_id / f"track_{track_id}.json"


def write_track_checkpoint(
    output_root: Path,
    video_id: str,
    track_id: int,
    manifest_rows: list[dict[str, Any]],
    track_summary: dict[str, Any],
) -> None:
    path = track_checkpoint_path(output_root, video_id, track_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(
        json.dumps(
            {
                "video_id": video_id,
                "track_id": track_id,
                "manifest_rows": manifest_rows,
                "track_summary": track_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_track_checkpoint(
    output_root: Path,
    video_id: str,
    track_id: int,
    expected_frames: set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    path = track_checkpoint_path(output_root, video_id, track_id)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = list(payload["manifest_rows"])
    summary = dict(payload["track_summary"])
    checkpoint_frames = {int(row["frame_index"]) for row in rows}
    if checkpoint_frames != expected_frames:
        raise RuntimeError(
            f"Checkpoint frame mismatch for {video_id} track {track_id}: "
            f"expected {len(expected_frames)}, found {len(checkpoint_frames)}"
        )
    for row in rows:
        if row["mask_status"] != "ok":
            continue
        mask_path = output_root / str(row["mask_path"])
        if not mask_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint mask is missing for {video_id} track {track_id}: {mask_path}"
            )
    return rows, summary


def write_progress_tables(
    output_root: Path,
    manifest_rows: list[dict[str, Any]],
    track_summaries: list[dict[str, Any]],
) -> None:
    write_csv(output_root / "sam2_mask_manifest.csv", manifest_rows)
    write_csv(output_root / "track_summary.csv", track_summaries)


def resolve(config_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (config_root / path).resolve()


def load_sources(path: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    config_root = path.resolve().parent
    mapping_path = resolve(config_root, str(config["mapping_csv"]))
    mapping = read_csv(mapping_path, REQUIRED_MAPPING)
    sources = list(config.get("sources", []))
    for source in sources:
        source["video"] = str(resolve(config_root, str(source["video"])))
        source["tracks_csv"] = str(resolve(config_root, str(source["tracks_csv"])))
    return mapping, sources


def expand_box(
    row: dict[str, str],
    width: int,
    height: int,
    fraction: float,
) -> np.ndarray:
    x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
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


def select_prompt(rows: list[dict[str, str]]) -> dict[str, str]:
    return max(
        rows,
        key=lambda row: (
            float(row["confidence"]),
            (float(row["x2"]) - float(row["x1"]))
            * (float(row["y2"]) - float(row["y1"])),
            -int(row["frame_index"]),
        ),
    )


def extract_frame_span(
    video_path: Path,
    output_dir: Path,
    start_frame: int,
    end_frame: int,
    jpeg_quality: int,
) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for global_index in range(start_frame, end_frame + 1):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {global_index} from {video_path}")
            local_index = global_index - start_frame
            output = output_dir / f"{local_index:06d}.jpg"
            if not cv2.imwrite(
                str(output), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            ):
                raise RuntimeError(f"Could not write temporary SAM2 frame: {output}")
    finally:
        capture.release()
    return height, width


def autocast_context(torch: Any, device: str):
    if device.startswith("cuda"):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def propagated_masks(
    predictor: Any,
    state: Any,
    torch: Any,
    device: str,
    seed_local_frame: int,
    local_frame_count: int,
    threshold: float,
) -> Iterator[tuple[int, np.ndarray]]:
    with torch.inference_mode(), autocast_context(torch, device):
        for frame_index, object_ids, logits in predictor.propagate_in_video(
            state,
            start_frame_idx=seed_local_frame,
            max_frame_num_to_track=local_frame_count - seed_local_frame,
            reverse=False,
        ):
            object_index = list(object_ids).index(1)
            yield int(frame_index), (
                logits[object_index, 0].detach().float().cpu().numpy() > threshold
            )
        for frame_index, object_ids, logits in predictor.propagate_in_video(
            state,
            start_frame_idx=seed_local_frame,
            max_frame_num_to_track=seed_local_frame + 1,
            reverse=True,
        ):
            if int(frame_index) == seed_local_frame:
                continue
            object_index = list(object_ids).index(1)
            yield int(frame_index), (
                logits[object_index, 0].detach().float().cpu().numpy() > threshold
            )


def box_diagnostics(mask: np.ndarray, row: dict[str, str]) -> dict[str, Any]:
    height, width = mask.shape
    x1 = max(0, min(width, int(np.floor(float(row["x1"])))))
    y1 = max(0, min(height, int(np.floor(float(row["y1"])))))
    x2 = max(x1, min(width, int(np.ceil(float(row["x2"])))))
    y2 = max(y1, min(height, int(np.ceil(float(row["y2"])))))
    mask_area = int(np.count_nonzero(mask))
    box_area = max(0, x2 - x1) * max(0, y2 - y1)
    overlap = int(np.count_nonzero(mask[y1:y2, x1:x2]))
    bounds = mask_bounds(mask)
    return {
        "mask_area_px": mask_area,
        "detector_box_area_px": box_area,
        "mask_fraction_inside_detector_box": overlap / mask_area if mask_area else None,
        "detector_box_fraction_covered_by_mask": overlap / box_area if box_area else None,
        "mask_x1": bounds[0] if bounds else None,
        "mask_y1": bounds[1] if bounds else None,
        "mask_x2": bounds[2] if bounds else None,
        "mask_y2": bounds[3] if bounds else None,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        import sam2
        from sam2.build_sam import build_sam2_video_predictor_hf
    except ImportError as exc:
        raise RuntimeError("Run this command in the dedicated SAM2 environment") from exc

    source_config = Path(args.source_config).resolve()
    output_root = Path(args.output_root).resolve()
    if output_root.exists() and any(output_root.iterdir()) and not args.resume:
        raise FileExistsError(f"Output must be empty to preserve provenance: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    mapping, sources = load_sources(source_config)
    requested = {(row["video_id"], int(row["track_id"])) for row in mapping}
    process_only = args.process_only_video_tracks
    missing_process_only = process_only - requested
    if missing_process_only:
        raise ValueError(
            "Requested process-only tracks are absent from the mapping: "
            f"{sorted(missing_process_only)}"
        )
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    predictor = build_sam2_video_predictor_hf(args.model_id, device=device)
    sam2_repo = Path(sam2.__file__).resolve().parents[1]
    try:
        sam2_commit = subprocess.check_output(
            ["git", "-C", str(sam2_repo), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        sam2_commit = None

    manifest_rows: list[dict[str, Any]] = []
    track_summaries: list[dict[str, Any]] = []
    stopped_after_requested_track = False
    for source in sources:
        video_id = str(source["video_id"])
        wanted_ids = {track_id for source_id, track_id in requested if source_id == video_id}
        if not wanted_ids:
            continue
        tracks = read_csv(Path(source["tracks_csv"]), REQUIRED_TRACKS)
        by_track: dict[int, list[dict[str, str]]] = {}
        for row in tracks:
            track_id = int(row["track_id"])
            if track_id in wanted_ids:
                by_track.setdefault(track_id, []).append(row)
        missing_tracks = wanted_ids - set(by_track)
        if missing_tracks:
            raise ValueError(f"Missing mapped tracks for {video_id}: {sorted(missing_tracks)}")

        for track_id, rows in sorted(by_track.items()):
            rows.sort(key=lambda row: int(row["frame_index"]))
            row_by_frame = {int(row["frame_index"]): row for row in rows}
            if args.resume:
                checkpoint = load_track_checkpoint(
                    output_root,
                    video_id,
                    track_id,
                    set(row_by_frame),
                )
                if checkpoint is not None:
                    checkpoint_rows, checkpoint_summary = checkpoint
                    manifest_rows.extend(checkpoint_rows)
                    track_summaries.append(checkpoint_summary)
                    write_progress_tables(output_root, manifest_rows, track_summaries)
                    print(
                        f"SAM2 {video_id} track {track_id}: resumed validated "
                        f"checkpoint ({checkpoint_summary['usable_mask_count']}/"
                        f"{checkpoint_summary['expected_observation_count']} usable masks)",
                        flush=True,
                    )
                    if args.stop_after_track_id == track_id:
                        stopped_after_requested_track = True
                        break
                    continue
            if process_only and (video_id, track_id) not in process_only:
                continue
            start_frame = min(row_by_frame)
            end_frame = max(row_by_frame)
            prompt = select_prompt(rows)
            prompt_global = int(prompt["frame_index"])
            prompt_local = prompt_global - start_frame
            with tempfile.TemporaryDirectory(
                prefix=f"sam2_{video_id}_{track_id}_",
                dir=args.work_dir,
            ) as temp_dir:
                frame_dir = Path(temp_dir) / "frames"
                frame_height, frame_width = extract_frame_span(
                    Path(source["video"]),
                    frame_dir,
                    start_frame,
                    end_frame,
                    args.jpeg_quality,
                )
                prompt_box = expand_box(
                    prompt,
                    frame_width,
                    frame_height,
                    args.box_expansion_fraction,
                )
                with torch.inference_mode(), autocast_context(torch, device):
                    state = predictor.init_state(
                        str(frame_dir),
                        offload_video_to_cpu=True,
                        offload_state_to_cpu=args.offload_state_to_cpu,
                    )
                    predictor.add_new_points_or_box(
                        state,
                        frame_idx=prompt_local,
                        obj_id=1,
                        box=prompt_box,
                    )
                produced: dict[int, dict[str, Any]] = {}
                for local_index, mask in propagated_masks(
                        predictor,
                        state,
                        torch,
                        device,
                        prompt_local,
                        end_frame - start_frame + 1,
                        args.mask_logit_threshold,
                    ):
                    frame_index = local_index + start_frame
                    row = row_by_frame.get(frame_index)
                    if row is None:
                        continue
                    status = "ok" if np.any(mask) else "empty_mask"
                    mask_path_value = ""
                    mask_uint8 = mask.astype(np.uint8) * 255
                    diagnostics = box_diagnostics(mask_uint8, row)
                    if status == "ok":
                        relative = (
                            Path("masks")
                            / video_id
                            / f"track_{track_id}"
                            / f"frame_{frame_index:06d}.png"
                        )
                        output = output_root / relative
                        output.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(output), mask_uint8):
                            raise RuntimeError(f"Could not write SAM2 mask: {output}")
                        mask_path_value = str(relative)
                    produced[frame_index] = {
                        "mask_status": status,
                        "mask_path": mask_path_value,
                        **diagnostics,
                    }
                predictor.reset_state(state)

            ok_count = 0
            current_manifest_rows: list[dict[str, Any]] = []
            for frame_index, row in row_by_frame.items():
                mask_result = produced.get(
                    frame_index,
                    {"mask_status": "missing_propagation_output", "mask_path": ""},
                )
                if mask_result["mask_status"] == "ok":
                    ok_count += 1
                current_manifest_rows.append(
                    {
                        "schema_version": SAM2_MASK_SCHEMA_VERSION,
                        "mask_method": SAM2_MASK_METHOD,
                        "video_id": video_id,
                        "track_id": track_id,
                        "frame_index": frame_index,
                        "detector_confidence": float(row["confidence"]),
                        "detector_x1": float(row["x1"]),
                        "detector_y1": float(row["y1"]),
                        "detector_x2": float(row["x2"]),
                        "detector_y2": float(row["y2"]),
                        "prompt_frame_index": prompt_global,
                        "prompt_detector_confidence": float(prompt["confidence"]),
                        "prompt_box_x1": float(prompt_box[0]),
                        "prompt_box_y1": float(prompt_box[1]),
                        "prompt_box_x2": float(prompt_box[2]),
                        "prompt_box_y2": float(prompt_box[3]),
                        **mask_result,
                    }
                )
            current_track_summary = {
                "video_id": video_id,
                "track_id": track_id,
                "first_frame_index": start_frame,
                "last_frame_index": end_frame,
                "expected_observation_count": len(rows),
                "usable_mask_count": ok_count,
                "prompt_frame_index": prompt_global,
                "prompt_detector_confidence": float(prompt["confidence"]),
            }
            write_track_checkpoint(
                output_root,
                video_id,
                track_id,
                current_manifest_rows,
                current_track_summary,
            )
            manifest_rows.extend(current_manifest_rows)
            track_summaries.append(current_track_summary)
            write_progress_tables(output_root, manifest_rows, track_summaries)
            print(
                f"SAM2 {video_id} track {track_id}: {ok_count}/{len(rows)} usable masks",
                flush=True,
            )
            if args.stop_after_track_id == track_id:
                stopped_after_requested_track = True
                break

        if stopped_after_requested_track:
            break

    manifest_csv = output_root / "sam2_mask_manifest.csv"
    write_csv(manifest_csv, manifest_rows)
    write_csv(output_root / "track_summary.csv", track_summaries)
    manifest = {
        "schema_version": SAM2_MASK_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mask_method": SAM2_MASK_METHOD,
        "source_config": str(source_config),
        "model_id": args.model_id,
        "sam2_repo": str(sam2_repo),
        "sam2_commit": sam2_commit,
        "device": device,
        "prompt_selection": "highest_detector_confidence_then_largest_box_then_earliest_frame",
        "prompt_type": "expanded_detector_box",
        "box_expansion_fraction": args.box_expansion_fraction,
        "mask_logit_threshold": args.mask_logit_threshold,
        "retention_policy": "only_frames_where_botsort_emitted_the_track_id",
        "diagnostic_policy": "record_only_no_automatic_mask_removal",
        "run_status": (
            "paused_after_requested_track"
            if stopped_after_requested_track
            else (
                "paused_after_requested_tracks"
                if process_only and process_only != requested
                else "completed"
            )
        ),
        "stop_after_track_id": args.stop_after_track_id,
        "mapped_track_count": len(track_summaries),
        "expected_observation_count": len(manifest_rows),
        "usable_mask_count": sum(row["mask_status"] == "ok" for row in manifest_rows),
        "manifest_csv": str(manifest_csv),
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--work-dir")
    parser.add_argument("--model-id", default="facebook/sam2.1-hiera-large")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--box-expansion-fraction", type=float, default=0.15)
    parser.add_argument("--mask-logit-threshold", type=float, default=0.0)
    parser.add_argument("--jpeg-quality", type=int, default=100)
    parser.add_argument("--offload-state-to-cpu", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse validated per-track checkpoints and continue incomplete tracks.",
    )
    parser.add_argument(
        "--stop-after-track-id",
        type=int,
        help="Exit cleanly after checkpointing this track ID.",
    )
    parser.add_argument(
        "--process-only-video-track",
        action="append",
        default=[],
        metavar="VIDEO_ID:TRACK_ID",
        help=(
            "With --resume, process only the named missing video/track pair while "
            "still loading every existing checkpoint into the aggregate manifest. "
            "May be repeated."
        ),
    )
    args = parser.parse_args()
    if args.box_expansion_fraction < 0:
        parser.error("--box-expansion-fraction must be nonnegative")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    process_only_video_tracks: set[tuple[str, int]] = set()
    for value in args.process_only_video_track:
        try:
            video_id, track_id_text = value.rsplit(":", 1)
            track_id = int(track_id_text)
        except (ValueError, TypeError):
            parser.error(
                "--process-only-video-track must use VIDEO_ID:TRACK_ID format"
            )
        if not video_id:
            parser.error("--process-only-video-track requires a nonempty VIDEO_ID")
        process_only_video_tracks.add((video_id, track_id))
    args.process_only_video_tracks = process_only_video_tracks
    return args


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), indent=2))
