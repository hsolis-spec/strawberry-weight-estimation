from __future__ import annotations

import unittest

from weight_estimation_models.plot_final_pruned_candidate_performance import (
    calculate_candidate_metrics,
)


class CandidatePerformanceMapTests(unittest.TestCase):
    def test_metrics_use_mean_signed_error_and_mean_huber_loss(self) -> None:
        registry = [
            {
                "candidate_id": "candidate_a",
                "family": "direct_sam2_area_depthpro_huber_weight",
            }
        ]
        residuals = [0.0, 3.0, 10.0] + [0.0] * 8
        predictions = [
            {
                "candidate_id": "candidate_a",
                "signed_weight_error_g": str(residual),
            }
            for residual in residuals
        ]
        metrics = calculate_candidate_metrics(registry, predictions)
        self.assertEqual(len(metrics), 1)
        self.assertAlmostEqual(metrics[0]["mean_signed_error_g"], 13.0 / 11.0)
        self.assertAlmostEqual(metrics[0]["mean_huber_loss"], 42.0 / 11.0)


if __name__ == "__main__":
    unittest.main()
