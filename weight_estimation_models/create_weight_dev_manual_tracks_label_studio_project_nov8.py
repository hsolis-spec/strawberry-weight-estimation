"""Create the prepared manual-track project in the local Label Studio database."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sqlite3
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE_DIR = PROJECT_ROOT / "label_studio_data/weight_dev_manual_tracks_nov8"
DEFAULT_DB = Path.home() / "Library/Application Support/label-studio/label_studio.sqlite3"
DEFAULT_TITLE = "Weight Dev Manual Tracks - Oct24 Pass 1"
DEFAULT_TEMPLATE_PROJECT_ID = 37
DEFAULT_PORT = 8081


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")


def create_project(
    db_path: Path,
    package_dir: Path,
    title: str,
    template_project_id: int,
    port: int,
) -> dict[str, Any]:
    tasks = json.loads(
        (package_dir / "label_studio_import_tasks.json").read_text(encoding="utf-8")
    )
    label_config = (package_dir / "label_studio_label_config.xml").read_text(
        encoding="utf-8"
    )
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    cursor = connection.cursor()

    existing = cursor.execute(
        "select id, title from project where title = ? and deleted_at is null order by id desc",
        (title,),
    ).fetchone()
    if existing is not None:
        connection.close()
        return {
            "project_id": int(existing["id"]),
            "project_url": f"http://localhost:{port}/projects/{int(existing['id'])}",
            "task_count": 1,
            "created": False,
            "reason": "project_with_same_title_already_exists",
        }

    template = cursor.execute(
        "select * from project where id = ?", (template_project_id,)
    ).fetchone()
    if template is None:
        connection.close()
        raise RuntimeError(f"Template project {template_project_id} not found")

    backup_path = package_dir / "label_studio_db_backup_before_project_creation.sqlite3"
    backup_connection = sqlite3.connect(backup_path)
    connection.backup(backup_connection)
    backup_connection.close()

    now = utc_now()
    columns = [row[1] for row in cursor.execute("pragma table_info(project)").fetchall()]
    insert_columns = [column for column in columns if column != "id"]
    row = dict(template)
    row.update(
        {
            "title": title[:50],
            "label_config": label_config,
            "expert_instruction": (
                "Manually track only the listed physical strawberry identities. "
                "Never allow a sequence to switch berries."
            ),
            "show_instruction": 1,
            "model_version": "",
            "data_types": json.dumps({"video": "Video"}),
            "is_published": 1,
            "created_at": now,
            "updated_at": now,
            "created_by_id": 1,
            "show_skip_button": 1,
            "show_collab_predictions": 0,
            "sampling": "Sequential sampling",
            "overlap_cohort_percentage": 100,
            "show_overlap_first": 0,
            "token": secrets.token_urlsafe(30)[:40],
            "result_count": 0,
            "organization_id": 1,
            "is_draft": 0,
            "description": (
                "One Rec.709 SDR video for manual recovery of missing berries and "
                "replacement of identity-mixed automatic tracks."
            ),
            "color": "#FFFFFF",
            "enable_empty_annotation": 1,
            "maximum_annotations": 1,
            "min_annotations_to_start_training": 0,
            "show_annotation_history": 0,
            "show_ground_truth_first": 0,
            "evaluate_predictions_automatically": 0,
            "reveal_preannotations_interactively": 0,
            "skip_queue": "REQUEUE_FOR_OTHERS",
            "pinned_at": None,
            "deleted_at": None,
            "deleted_by_id": None,
            "purge_at": None,
            "annotator_evaluation_enabled": 0,
        }
    )
    placeholders = ", ".join(["?"] * len(insert_columns))
    cursor.execute(
        f"insert into project ({', '.join(insert_columns)}) values ({placeholders})",
        [row.get(column) for column in insert_columns],
    )
    project_id = int(cursor.lastrowid)
    cursor.execute(
        """
        insert into projects_projectmember
        (enabled, created_at, updated_at, project_id, user_id)
        values (?, ?, ?, ?, ?)
        """,
        (1, now, now, project_id, 1),
    )
    task_ids = []
    for inner_id, task in enumerate(tasks, start=1):
        cursor.execute(
            """
            insert into task
            (data, created_at, updated_at, is_labeled, project_id, meta, overlap,
             file_upload_id, updated_by_id, inner_id, total_annotations,
             cancelled_annotations, total_predictions, comment_count,
             last_comment_updated_at, unresolved_comment_count,
             precomputed_agreement, allow_skip)
            values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                json.dumps(task["data"]),
                now,
                now,
                0,
                project_id,
                json.dumps(task.get("meta", {})),
                1,
                None,
                None,
                inner_id,
                0,
                0,
                0,
                0,
                None,
                0,
                None,
                1,
            ),
        )
        task_ids.append(int(cursor.lastrowid))
    connection.commit()
    connection.close()
    return {
        "project_id": project_id,
        "project_url": f"http://localhost:{port}/projects/{project_id}",
        "task_count": len(task_ids),
        "task_ids": task_ids,
        "created": True,
        "database_backup": str(backup_path.resolve()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=DEFAULT_PACKAGE_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--template-project-id", type=int, default=DEFAULT_TEMPLATE_PROJECT_ID)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = create_project(
        args.db.resolve(),
        args.package_dir.resolve(),
        args.title,
        args.template_project_id,
        args.port,
    )
    output = args.package_dir.resolve() / "label_studio_project_summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
