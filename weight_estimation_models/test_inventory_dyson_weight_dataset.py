from __future__ import annotations

import unittest

from weight_estimation_models.inventory_dyson_weight_dataset import (
    match_points_to_annotations,
)


class DysonAnnotationMatchingTests(unittest.TestCase):
    def test_unique_containing_boxes_are_matched(self) -> None:
        annotations = [
            {"bbox": [0, 0, 20, 20]},
            {"bbox": [30, 30, 50, 50]},
        ]
        matches = match_points_to_annotations([(10, 10), (40, 40)], annotations)
        self.assertEqual(
            matches,
            [(0, "point_inside_bbox"), (1, "point_inside_bbox")],
        )

    def test_annotations_are_not_reused(self) -> None:
        annotations = [
            {"bbox": [0, 0, 20, 20]},
            {"bbox": [30, 30, 50, 50]},
        ]
        matches = match_points_to_annotations([(10, 10), (12, 12)], annotations)
        self.assertEqual({match[0] for match in matches}, {0, 1})
        self.assertIn("nearest_unique_bbox", {match[1] for match in matches})


if __name__ == "__main__":
    unittest.main()
