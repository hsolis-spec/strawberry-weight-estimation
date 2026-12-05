"""Export completed Label Studio manual tracks into auditable tracking tables."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from statistics import median
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = (
    Path.home()
    / "Library/Application Support/label-studio/label_studio.sqlite3"
)
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "label_studio_data/weight_dev_manual_tracks_nov8/completed_export_nov9"
)
PROJECT_ID = 46
VIDEO_ID = "PXL_20261024_211735194"
FPS = 29.997248507614454
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
PARKING_MIN_X_PERCENT = 95.0
PARKING_MAX_Y_PERCENT = 5.0

SPREADSHEET_COLUMNS = (
    "video_id",
    "track_id",
    "track_label",
    "start_frame_index",
    "end_frame_index",
    "start_time_seconds",
    "end_time_seconds",
    "unique_frame_count",
    "max_confidence",
    "mean_confidence",
    "median_width_px",
    "median_height_px",
    "physical_berry_id",
    "other_video_track_label",
    "is_strawberry",
    "is_assessable",
    "recorded_weight_g",
    "is_underripe",
    "abnormal_shape",
    "damaged_inedible",
    "discolored",
    "no_visible_defects",
    "quality_notes",
    "match_status",
    "match_notes",
)


def read_latest_completion(db_path: Path, project_id: int) -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    task = connection.execute(
        "select id, data, meta from task where project_id = ? order by id desc limit 1",
        (project_id,),
    ).fetchone()
    completion = connection.execute(
        """
        select id, result, created_at, updated_at, result_count, task_id,
               completed_by_id, unique_id
        from task_completion
        where project_id = ? and was_cancelled = 0
        order by updated_at desc, id desc
        limit 1
        """,
        (project_id,),
    ).fetchone()
    connection.close()
    if task is None or completion is None:
        raise RuntimeError(f"No completed annotation found for project {project_id}")
    if int(completion["task_id"]) != int(task["id"]):
        raise RuntimeError("Latest completion does not belong to the project task")
    return {
        "project_id": project_id,
        "task_id": int(task["id"]),
        "task_data": json.loads(task["data"]),
        "task_meta": json.loads(task["meta"]),
        "annotation": {
            "id": int(completion["id"]),
            "created_at": completion["created_at"],
            "updated_at": completion["updated_at"],
            "result_count": int(completion["result_count"]),
            "completed_by_id": completion["completed_by_id"],
            "unique_id": completion["unique_id"],
            "result": json.loads(completion["result"]),
        },
    }


def interpolate_sequence(sequence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    points = sorted(sequence, key=lambda point: int(point["frame"]))
    if not points:
        return []
    expanded: dict[int, dict[str, Any]] = {}
    numeric_fields = ("x", "y", "width", "height", "rotation")
    for left, right in zip(points, points[1:]):
        left_frame = int(left["frame"])
        right_frame = int(right["frame"])
        if right_frame <= left_frame:
            raise ValueError("Video rectangle sequence frames must increase")
        if not left.get("enabled", True) or not right.get("enabled", True):
            continue
        span = right_frame - left_frame
        for frame in range(left_frame, right_frame):
            ratio = (frame - left_frame) / span
            value = {
                field: float(left[field])
                + ratio * (float(right[field]) - float(left[field]))
                for field in numeric_fields
            }
            value.update({"frame": frame, "enabled": True})
            expanded[frame] = value
    final = points[-1]
    if final.get("enabled", True):
        expanded[int(final["frame"])] = {
            **{field: float(final[field]) for field in numeric_fields},
            "frame": int(final["frame"]),
            "enabled": True,
        }
    return [expanded[frame] for frame in sorted(expanded)]


def trim_parked_endpoint(
    sequence: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Remove the first upper-right parking keyframe and anything after it."""
    points = sorted(sequence, key=lambda point: int(point["frame"]))
    for index, point in enumerate(points):
        if (
            float(point["x"]) >= PARKING_MIN_X_PERCENT
            and float(point["y"]) <= PARKING_MAX_Y_PERCENT
        ):
            retained_through = (
                int(points[index - 1]["frame"]) if index > 0 else None
            )
            return points[:index], {
                "parking_frame_label_studio": int(point["frame"]),
                "retained_through_frame_label_studio": retained_through,
                "parking_x_percent": float(point["x"]),
                "parking_y_percent": float(point["y"]),
            }
    return points, None


def physical_berry_id(result: dict[str, Any]) -> int:
    labels = result.get("value", {}).get("labels", [])
    if len(labels) != 1 or not labels[0].startswith("berry_"):
        raise ValueError(f"Unexpected manual-track label: {labels}")
    return int(labels[0].split("_", 1)[1])


def build_exports(
    payload: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    parking_trims: list[dict[str, Any]] = []
    for result in payload["annotation"]["result"]:
        if result.get("type") != "videorectangle":
            continue
        berry_id = physical_berry_id(result)
        sequence, parking_trim = trim_parked_endpoint(
            result["value"].get("sequence", [])
        )
        if parking_trim is not None:
            parking_trims.append(
                {
                    "physical_berry_id": berry_id,
                    "track_label": f"M{berry_id:03d}",
                    "result_id": result["id"],
                    **parking_trim,
                }
            )
        expanded = interpolate_sequence(sequence)
        if not expanded:
            continue
        grouped.setdefault(berry_id, []).append(
            {"result_id": result["id"], "frames": expanded}
        )

    per_frame_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for berry_id in sorted(grouped):
        frame_map: dict[int, dict[str, Any]] = {}
        source_ids: set[str] = set()
        berry_parking_trim_count = sum(
            trim["physical_berry_id"] == berry_id for trim in parking_trims
        )
        for segment in grouped[berry_id]:
            source_ids.add(segment["result_id"])
            for point in segment["frames"]:
                frame_index = int(point["frame"]) - 1
                if frame_index in frame_map:
                    raise ValueError(
                        f"Overlapping manual segments for berry {berry_id}, frame {frame_index}"
                    )
                frame_map[frame_index] = point
        widths: list[float] = []
        heights: list[float] = []
        for frame_index in sorted(frame_map):
            point = frame_map[frame_index]
            x = float(point["x"]) * FRAME_WIDTH / 100.0
            y = float(point["y"]) * FRAME_HEIGHT / 100.0
            width = float(point["width"]) * FRAME_WIDTH / 100.0
            height = float(point["height"]) * FRAME_HEIGHT / 100.0
            widths.append(width)
            heights.append(height)
            per_frame_rows.append(
                {
                    "video_id": VIDEO_ID,
                    "track_id": 1000 + berry_id,
                    "track_label": f"M{berry_id:03d}",
                    "physical_berry_id": berry_id,
                    "frame_index": frame_index,
                    "time_seconds": frame_index / FPS,
                    "x1_px": x,
                    "y1_px": y,
                    "x2_px": x + width,
                    "y2_px": y + height,
                    "width_px": width,
                    "height_px": height,
                    "source_result_ids": ";".join(sorted(source_ids)),
                    "annotation_source": "label_studio_project_46",
                }
            )
        frames = sorted(frame_map)
        summary_rows.append(
            {
                "video_id": VIDEO_ID,
                "track_id": 1000 + berry_id,
                "track_label": f"M{berry_id:03d}",
                "start_frame_index": frames[0],
                "end_frame_index": frames[-1],
                "start_time_seconds": frames[0] / FPS,
                "end_time_seconds": frames[-1] / FPS,
                "unique_frame_count": len(frames),
                "max_confidence": "",
                "mean_confidence": "",
                "median_width_px": median(widths),
                "median_height_px": median(heights),
                "physical_berry_id": berry_id,
                "other_video_track_label": "",
                "is_strawberry": 1,
                "is_assessable": "",
                "recorded_weight_g": "",
                "is_underripe": "",
                "abnormal_shape": "",
                "damaged_inedible": "",
                "discolored": "",
                "no_visible_defects": "",
                "quality_notes": "",
                "match_status": "manual_label_studio",
                "match_notes": (
                    f"Project 46 annotation {payload['annotation']['id']}; "
                    f"{len(grouped[berry_id])} sequence(s); "
                    f"result IDs {';'.join(sorted(source_ids))}; "
                    f"{berry_parking_trim_count} upper-right parking "
                    f"endpoint(s) excluded"
                ),
            }
        )
    return per_frame_rows, summary_rows, parking_trims


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...] | None = None) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    fieldnames = list(columns or tuple(rows[0]))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(db_path: Path, output_dir: Path, project_id: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = read_latest_completion(db_path, project_id)
    per_frame_rows, summary_rows, parking_trims = build_exports(payload)
    raw_export = output_dir / "label_studio_project_46_completed_export.json"
    raw_export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    per_frame_csv = output_dir / "manual_track_boxes_per_frame.csv"
    summary_csv = output_dir / "manual_track_summary_for_numbers.csv"
    write_csv(per_frame_csv, per_frame_rows)
    write_csv(summary_csv, summary_rows, SPREADSHEET_COLUMNS)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_id": project_id,
        "annotation_id": payload["annotation"]["id"],
        "result_objects": len(payload["annotation"]["result"]),
        "physical_berry_count": len(summary_rows),
        "physical_berry_ids": [row["physical_berry_id"] for row in summary_rows],
        "per_frame_box_count": len(per_frame_rows),
        "parking_filter": {
            "rule": (
                f"truncate each result before first keyframe with "
                f"x >= {PARKING_MIN_X_PERCENT}% and y <= {PARKING_MAX_Y_PERCENT}%"
            ),
            "trimmed_result_count": len(parking_trims),
            "trimmed_results": parking_trims,
        },
        "raw_export": str(raw_export.resolve()),
        "per_frame_csv": str(per_frame_csv.resolve()),
        "summary_csv": str(summary_csv.resolve()),
        "frame_indexing": "zero_based_in_csv; Label Studio source is one_based",
        "replacement_auto_tracks": ["T008", "T045", "T057"],
    }
    (output_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--project-id", type=int, default=PROJECT_ID)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(
        json.dumps(
            run(args.db.resolve(), args.output_dir.resolve(), args.project_id),
            indent=2,
        )
    )
