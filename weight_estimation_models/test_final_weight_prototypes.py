from __future__ import annotations

import unittest

import numpy as np

from weight_estimation_models.extract_sam2_max_area_depth_features import (
    select_maximum_area_view,
)
from weight_estimation_models.fit_final_weight_prototypes import (
    fit_capped_affine,
    fit_huber_polynomial,
    fit_quadratic,
    huber_losses,
    quadratic_predictions,
)


class FinalWeightPrototypeTest(unittest.TestCase):
    def test_capped_affine_respects_intercept_bound(self) -> None:
        x = np.asarray([1.0, 2.0, 3.0, 4.0])
        y = 2.0 * x + 20.0
        slope, intercept = fit_capped_affine(
            x, y, intercept_min=0.0, intercept_max=5.0
        )
        self.assertAlmostEqual(intercept, 5.0, places=6)
        self.assertGreaterEqual(slope, 0.0)

    def test_quadratic_recovers_known_curve(self) -> None:
        x = np.linspace(1.0, 5.0, 10)
        expected = np.asarray([2.0, -3.0, 7.0])
        y = quadratic_predictions(x, expected)
        raw, _, _, _ = fit_quadratic(x, y)
        np.testing.assert_allclose(raw, expected, rtol=1e-10, atol=1e-10)

    def test_huber_loss_delta(self) -> None:
        residuals = np.asarray([0.0, 2.0, 5.0, 8.0, -8.0])
        losses = huber_losses(residuals, 5.0)
        np.testing.assert_allclose(losses, [0.0, 2.0, 12.5, 27.5, 27.5])

    def test_huber_raw_equation_matches_standardized_fit(self) -> None:
        x = np.asarray([100, 150, 210, 280, 360, 450, 550, 670], dtype=float)
        y = np.asarray([0.6, 0.8, 0.7, 1.1, 1.0, 1.3, 1.2, 1.5])
        target = 0.002 * x + 4.0 * y + 10.0
        result = fit_huber_polynomial(x, y, target, delta=5.0)
        np.testing.assert_allclose(result["predictions"], target, atol=1e-6)

    def test_maximum_area_view_tiebreaks_on_confidence(self) -> None:
        views = [
            {
                "full_mask": "a.png",
                "mask_area_px": 10,
                "detector_confidence": 0.1,
                "frame_index": 1,
            },
            {
                "full_mask": "b.png",
                "mask_area_px": 10,
                "detector_confidence": 0.9,
                "frame_index": 2,
            },
        ]
        import weight_estimation_models.extract_sam2_max_area_depth_features as module

        original = module.mask_touches_edge
        module.mask_touches_edge = lambda _: False
        try:
            selected = select_maximum_area_view(
                module.PROJECT_ROOT, {"physical_berry_id": "test", "views": views}
            )
        finally:
            module.mask_touches_edge = original
        self.assertEqual(selected["frame_index"], 2)


if __name__ == "__main__":
    unittest.main()
