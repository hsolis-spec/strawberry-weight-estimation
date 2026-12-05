from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from weight_estimation_models.run_deterministic_slice_weight_pipeline import (
    sam2_mask_for_track_observation,
)
from weight_estimation_models.sam2_track_masks import Sam2MaskStore, mask_bounds


class Sam2MaskStoreTest(unittest.TestCase):
    def make_store(self, root: Path) -> Sam2MaskStore:
        mask = np.zeros((20, 30), dtype=np.uint8)
        mask[4:15, 3:18] = 255
        mask_path = root / "masks" / "v" / "track_7" / "frame_000012.png"
        mask_path.parent.mkdir(parents=True)
        cv2.imwrite(str(mask_path), mask)
        manifest = root / "sam2_mask_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "video_id",
                    "track_id",
                    "frame_index",
                    "mask_status",
                    "mask_path",
                    "mask_fraction_inside_detector_box",
                ],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "video_id": "v",
                    "track_id": 7,
                    "frame_index": 12,
                    "mask_status": "ok",
                    "mask_path": str(mask_path.relative_to(root)),
                    "mask_fraction_inside_detector_box": 0.5,
                }
            )
        return Sam2MaskStore(manifest)

    def test_loads_relative_mask_and_preserves_full_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self.make_store(Path(directory))
            mask, observation = store.load("v", 7, 12, expected_shape=(20, 30))
            self.assertEqual(mask_bounds(mask), (3, 4, 18, 15))
            self.assertEqual(observation.mask_status, "ok")

    def test_deterministic_crop_uses_mask_extent_not_detector_box(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self.make_store(Path(directory))
            row = {
                "video_id": "v",
                "track_id": "7",
                "frame_index": "12",
                "x1": "8",
                "y1": "7",
                "x2": "12",
                "y2": "11",
            }
            local_mask, bounds, metadata = sam2_mask_for_track_observation(
                (20, 30), row, store
            )
            self.assertEqual(bounds, (3, 4, 18, 15))
            self.assertEqual(local_mask.shape, (11, 15))
            self.assertEqual(metadata["mask_fraction_inside_detector_box"], "0.5")

    def test_coverage_rejects_missing_observation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = self.make_store(Path(directory))
            with self.assertRaisesRegex(ValueError, "coverage check failed"):
                store.validate_coverage(
                    [{"video_id": "v", "track_id": "8", "frame_index": "12"}]
                )


if __name__ == "__main__":
    unittest.main()
