from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from weight_estimation_models.build_multisource_weight_manifest import build


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class MultisourceManifestTests(unittest.TestCase):
    def test_builds_namespaced_grouped_manifest(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            source = root / "source"
            (source / "berries/a").mkdir(parents=True)
            for name in ("rgb.png", "mask.png"):
                Image.new("RGB", (8, 8)).save(source / "berries/a" / name)
            items = [
                {
                    "source_id": "test",
                    "physical_berry_id": "a",
                    "weight_g": "20",
                    "view_count": "1",
                    "split_group": "a",
                    "target_type": "measured_weight",
                    "license": "test-license",
                    "commercial_use_allowed": "False",
                }
            ]
            views = [
                {
                    "source_id": "test",
                    "physical_berry_id": "a",
                    "view": "1",
                    "rgb_crop": "berries/a/rgb.png",
                    "mask_crop": "berries/a/mask.png",
                    "realsense_raw_depth_crop": "",
                }
            ]
            write_csv(source / "items.csv", items)
            write_csv(source / "views.csv", views)
            config = {
                "partition_seed": "test",
                "sources": [
                    {
                        "source_id": "test",
                        "source_root": str(source.relative_to(Path.cwd())),
                        "physical_manifest": "items.csv",
                        "view_manifest": "views.csv",
                        "source_domain": "unit_test",
                        "partition_policy": "all_train",
                    }
                ],
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            result = build(config_path, root / "output")
            self.assertEqual(result["physical_berry_count"], 1)
            self.assertEqual(result["view_count"], 1)
            with (root / "output/physical_berries.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["item_id"], "test::a")
            self.assertEqual(rows[0]["training_partition"], "external_train")


if __name__ == "__main__":
    unittest.main()
