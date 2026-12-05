from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
from PIL import Image

from weight_estimation_models.build_dyson_regression_corpus import build


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class DysonRegressionCorpusTests(unittest.TestCase):
    def test_extracts_exact_crop_mask_and_depth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "source"
            output = Path(directory) / "derived"
            archive_path = dataset / "raw/strawberry_dataset2022/1.zip"
            archive_path.parent.mkdir(parents=True)
            image = Image.new("RGB", (20, 15), (100, 20, 20))
            image_bytes = io.BytesIO()
            image.save(image_bytes, format="PNG")
            depth_bytes = io.BytesIO()
            np.save(depth_bytes, np.ones((15, 20), dtype=np.float32))
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("1/001/example_1_rgb.png", image_bytes.getvalue())
                archive.writestr("1/001/example_1_rdepth.npy", depth_bytes.getvalue())

            annotation_path = dataset / "annotations/example.json"
            annotation_path.parent.mkdir(parents=True)
            annotation_path.write_text(
                json.dumps(
                    {
                        "annotations": [
                            {
                                "bbox": [4, 3, 14, 12],
                                "segmentation": [[4, 3, 14, 3, 14, 12, 4, 12]],
                            }
                        ]
                    }
                )
            )
            measurement = {
                "physical_berry_id": "berry_1",
                "weight_g": "20",
                "dimension_1_mm": "30",
                "dimension_2_mm": "25",
                "dimension_3_mm": "20",
                "measurement_qc_status": "pass",
            }
            write_csv(
                dataset / "manifests/physical_berry_measurements.csv",
                list(measurement),
                [measurement],
            )
            observation = {
                "physical_berry_id": "berry_1",
                "observation_qc_status": "pass",
                "annotation_match_status": "point_inside_bbox",
                "annotation_index": "0",
                "archive": "1.zip",
                "view": "1",
                "bbox_x1": "4",
                "bbox_y1": "3",
                "bbox_x2": "14",
                "bbox_y2": "12",
                "rgb_member": "1/001/example_1_rgb.png",
                "raw_depth_member": "1/001/example_1_rdepth.npy",
                "annotation_path": "annotations/example.json",
            }
            write_csv(
                dataset / "manifests/berry_view_observations.csv",
                list(observation),
                [observation],
            )

            result = build(dataset, output)
            self.assertEqual(result["physical_berry_count"], 1)
            self.assertEqual(result["view_count"], 1)
            with Image.open(output / "berries/berry_1/view_01_rgb.png") as crop_image:
                crop_size = crop_image.size
            with Image.open(output / "berries/berry_1/view_01_mask.png") as mask_image:
                mask_size = mask_image.size
            depth = np.load(output / "berries/berry_1/view_01_realsense_raw_depth.npy")
            self.assertEqual(crop_size, (10, 9))
            self.assertEqual(mask_size, crop_size)
            self.assertEqual(depth.shape, (9, 10))


if __name__ == "__main__":
    unittest.main()
