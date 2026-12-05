from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from weight_estimation_models.deterministic_slice_integration import (
    aggregate_values,
    apply_physical_parameters,
    integrate_mask_slices,
)


class SliceIntegrationTests(unittest.TestCase):
    def test_circle_recovers_sphere_volume_at_alpha_one(self) -> None:
        radius_px = 40
        centimeters_per_pixel = 0.1
        depth_m = 1.0
        focal_length_px = depth_m * 100.0 / centimeters_per_pixel
        mask = np.zeros((121, 121), dtype=np.uint8)
        cv2.circle(mask, (60, 60), radius_px, 255, thickness=cv2.FILLED)
        depth = np.full(mask.shape, depth_m, dtype=np.float32)

        result = integrate_mask_slices(
            mask,
            depth,
            focal_length_px=focal_length_px,
            slice_width_px=1.0,
            depth_statistic="median",
        )

        expected_radius_cm = radius_px * centimeters_per_pixel
        expected_volume_cm3 = (4.0 / 3.0) * math.pi * expected_radius_cm**3
        self.assertEqual(result.status, "ok")
        self.assertIsNotNone(result.unit_alpha_volume_cm3)
        self.assertAlmostEqual(
            float(result.unit_alpha_volume_cm3), expected_volume_cm3, delta=expected_volume_cm3 * 0.06
        )

    def test_physical_parameters_are_applied_only_when_supplied(self) -> None:
        unresolved = apply_physical_parameters(20.0, None, None)
        self.assertIsNone(unresolved["estimated_volume_cm3"])
        self.assertIsNone(unresolved["estimated_weight_g"])

        resolved = apply_physical_parameters(20.0, 0.75, 0.9)
        self.assertAlmostEqual(float(resolved["estimated_volume_cm3"]), 15.0)
        self.assertAlmostEqual(float(resolved["estimated_weight_g"]), 13.5)

    def test_track_aggregation_methods(self) -> None:
        values = [10.0, 20.0, 100.0]
        self.assertEqual(aggregate_values(values, "median"), 20.0)
        self.assertAlmostEqual(aggregate_values(values, "mean"), 130.0 / 3.0)
        self.assertAlmostEqual(
            aggregate_values(values, "confidence_weighted_mean", [1.0, 1.0, 0.0]),
            15.0,
        )

    def test_depth_percentiles_limit_extreme_values(self) -> None:
        mask = np.full((5, 5), 255, dtype=np.uint8)
        depth = np.linspace(1.0, 2.0, 25, dtype=np.float32).reshape(5, 5)
        depth[0, 0] = 0.01
        depth[-1, -1] = 50.0

        low = integrate_mask_slices(mask, depth, 1000.0, 5.0, "percentile_05")
        high = integrate_mask_slices(mask, depth, 1000.0, 5.0, "percentile_95")

        self.assertEqual(low.status, "ok")
        self.assertEqual(high.status, "ok")
        self.assertGreater(float(high.unit_alpha_volume_cm3), float(low.unit_alpha_volume_cm3))


if __name__ == "__main__":
    unittest.main()
