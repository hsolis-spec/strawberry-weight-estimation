"""Build a leakage-safe, source-aware multi-view weight-regression manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ITEM_FIELDS = {
    "source_id",
    "physical_berry_id",
    "weight_g",
    "view_count",
    "split_group",
    "target_type",
    "license",
    "commercial_use_allowed",
}
VIEW_FIELDS = {
    "source_id",
    "physical_berry_id",
    "view",
    "rgb_crop",
    "mask_crop",
    "realsense_raw_depth_crop",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def require_fields(path: Path, rows: list[dict[str, str]], required: set[str]) -> None:
    if not rows:
        raise ValueError(f"No rows found in {path}")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path}: missing fields {sorted(missing)}")


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def hash_partition(item_id: str, validation_fraction: float, seed: str) -> str:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "external_validation" if value < validation_fraction else "external_train"


def build(config_path: Path, output_root: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    sources = config.get("sources", [])
    if not sources:
        raise ValueError("Source config must contain at least one source")
    item_rows: list[dict[str, object]] = []
    view_rows: list[dict[str, object]] = []
    seen_items: set[str] = set()
    seen_observations: set[str] = set()

    for source in sources:
        source_id = str(source["source_id"])
        source_root = (PROJECT_ROOT / source["source_root"]).resolve()
        item_path = source_root / source["physical_manifest"]
        view_path = source_root / source["view_manifest"]
        items = read_csv(item_path)
        views = read_csv(view_path)
        require_fields(item_path, items, ITEM_FIELDS)
        require_fields(view_path, views, VIEW_FIELDS)
        source_items = {row["physical_berry_id"]: row for row in items}
        if len(source_items) != len(items):
            raise ValueError(f"{source_id}: duplicate physical_berry_id")
        views_by_berry: dict[str, list[dict[str, str]]] = {}
        for row in views:
            berry_id = row["physical_berry_id"]
            if berry_id not in source_items:
                raise ValueError(f"{source_id}: view references unknown berry {berry_id}")
            views_by_berry.setdefault(berry_id, []).append(row)

        partition_policy = source.get("partition_policy", "all_train")
        validation_fraction = float(source.get("validation_fraction", 0.0))
        for berry_id, row in sorted(source_items.items()):
            item_id = f"{source_id}::{berry_id}"
            if item_id in seen_items:
                raise ValueError(f"Duplicate namespaced item_id: {item_id}")
            seen_items.add(item_id)
            berry_views = sorted(
                views_by_berry.get(berry_id, []),
                key=lambda value: int(value["view"]),
            )
            if not berry_views:
                raise ValueError(f"{item_id}: no views")
            if int(row["view_count"]) != len(berry_views):
                raise ValueError(
                    f"{item_id}: item view_count={row['view_count']} but found {len(berry_views)}"
                )
            if partition_policy == "hash_train_validation":
                partition = hash_partition(
                    item_id,
                    validation_fraction,
                    str(config.get("partition_seed", "20261024")),
                )
            elif partition_policy == "all_train":
                partition = "external_train"
            elif partition_policy == "provided":
                partition = row.get("training_partition", "")
                if not partition:
                    raise ValueError(f"{item_id}: missing provided training_partition")
            else:
                raise ValueError(f"{source_id}: unknown partition_policy {partition_policy!r}")

            item_rows.append(
                {
                    "item_id": item_id,
                    "source_id": source_id,
                    "physical_berry_id": berry_id,
                    "split_group_id": f"{source_id}::{row['split_group']}",
                    "training_partition": partition,
                    "target_weight_g": float(row["weight_g"]),
                    "target_label_type": row["target_type"],
                    "target_uncertainty_g": source.get("target_uncertainty_g", ""),
                    "source_domain": source["source_domain"],
                    "view_count": len(berry_views),
                    "license": row["license"],
                    "commercial_use_allowed": row["commercial_use_allowed"],
                }
            )
            for view_index, view in enumerate(berry_views):
                observation_id = f"{item_id}::view_{int(view['view']):03d}"
                if observation_id in seen_observations:
                    raise ValueError(f"Duplicate observation_id: {observation_id}")
                seen_observations.add(observation_id)
                rgb_path = source_root / view["rgb_crop"]
                mask_path = source_root / view["mask_crop"]
                depth_path = (
                    source_root / view["realsense_raw_depth_crop"]
                    if view["realsense_raw_depth_crop"]
                    else None
                )
                for required_path in (rgb_path, mask_path):
                    if not required_path.is_file():
                        raise FileNotFoundError(required_path)
                if depth_path is not None and not depth_path.is_file():
                    raise FileNotFoundError(depth_path)
                view_rows.append(
                    {
                        "item_id": item_id,
                        "source_id": source_id,
                        "physical_berry_id": berry_id,
                        "observation_id": observation_id,
                        "view_order": view_index,
                        "source_view": int(view["view"]),
                        "rgb_path": portable_path(rgb_path),
                        "mask_path": portable_path(mask_path),
                        "depth_path": portable_path(depth_path) if depth_path else "",
                        "depth_modality": source.get("depth_modality", "none")
                        if depth_path
                        else "none",
                    }
                )

    groups: dict[str, set[str]] = {}
    for row in item_rows:
        groups.setdefault(str(row["split_group_id"]), set()).add(
            str(row["training_partition"])
        )
    leaking_groups = {group: values for group, values in groups.items() if len(values) > 1}
    if leaking_groups:
        raise ValueError(f"Split leakage detected: {leaking_groups}")

    output_root.mkdir(parents=True, exist_ok=True)
    for path, rows in (
        (output_root / "physical_berries.csv", item_rows),
        (output_root / "views.csv", view_rows),
    ):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    partition_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    for row in item_rows:
        partition = str(row["training_partition"])
        partition_counts[partition] = partition_counts.get(partition, 0) + 1
        source_id = str(row["source_id"])
        source_counts[source_id] = source_counts.get(source_id, 0) + 1
    summary = {
        "schema_version": "multisource_weight_regression_manifest_v1",
        "source_config": portable_path(config_path),
        "physical_berry_count": len(item_rows),
        "view_count": len(view_rows),
        "source_counts": source_counts,
        "partition_counts": partition_counts,
        "split_group_leakage_count": 0,
        "target_unit": "grams",
        "metric_unit": "one prediction per physical berry",
    }
    (output_root / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.config.resolve(), args.output_root.resolve()), indent=2))


if __name__ == "__main__":
    main()
