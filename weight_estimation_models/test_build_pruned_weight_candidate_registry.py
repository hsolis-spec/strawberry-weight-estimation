from __future__ import annotations

import unittest

import numpy as np

from weight_estimation_models.build_pruned_weight_candidate_registry import (
    DENSITY_MEAN,
    DENSITY_STD,
    huber_loss,
    sample_positive_densities,
)


class PrunedWeightRegistryTests(unittest.TestCase):
    def test_huber_loss_uses_quadratic_and_linear_regions(self) -> None:
        residuals = np.asarray([0.0, 3.0, 10.0])
        expected = (0.0 + 4.5 + 37.5) / 3.0
        self.assertAlmostEqual(huber_loss(residuals, 5.0), expected)

    def test_density_sampling_is_reproducible_and_positive(self) -> None:
        first = sample_positive_densities(500, 123)
        second = sample_positive_densities(500, 123)
        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.all(first > 0))
        self.assertLess(abs(float(first.mean()) - DENSITY_MEAN), DENSITY_STD)

    def test_density_sampling_changes_with_seed(self) -> None:
        first = sample_positive_densities(10, 123)
        second = sample_positive_densities(10, 124)
        self.assertFalse(np.array_equal(first, second))


if __name__ == "__main__":
    unittest.main()
