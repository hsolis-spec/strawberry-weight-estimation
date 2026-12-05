from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from weight_estimation_models.run_deterministic_slice_depth_scale_experiment import (
    run_experiment,
    sample_parameter_pairs,
    scaled_volume,
)


class DepthScaleExperimentTests(unittest.TestCase):
    def test_sampling_is_paired_bounded_and_repeatable(self) -> None:
        first = sample_parameter_pairs(100, 20261027, 0.5, 1.5, 1.0, 2.5)
        second = sample_parameter_pairs(100, 20261027, 0.5, 1.5, 1.0, 2.5)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 100)
        self.assertEqual(
            [row["parameter_pair_id"] for row in first], list(range(1, 101))
        )
        self.assertTrue(
            all(0.5 <= float(row["hidden_thickness_ratio_alpha"]) <= 1.5 for row in first)
        )
        self.assertTrue(
            all(1.0 <= float(row["depth_multiplier"]) <= 2.5 for row in first)
        )

    def test_depth_multiplier_scales_volume_cubically(self) -> None:
        self.assertAlmostEqual(scaled_volume(10.0, 0.8, 1.0), 8.0)
        self.assertAlmostEqual(scaled_volume(10.0, 0.8, 2.0), 64.0)

    def test_invalid_sampling_bounds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            sample_parameter_pairs(100, 1, 0.5, 1.5, 2.5, 1.0)

    def test_reduced_sweep_retains_every_candidate_berry_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            geometry = root / "geometry.csv"
            measurements = root / "measurements.csv"
            output = root / "output"
            geometry_rows = []
            measurement_rows = []
            for index in range(11):
                berry_id = f"berry_{index:02d}"
                measurement_rows.append(
                    {
                        "physical_berry_id": berry_id,
                        "recorded_volume_ml": "" if index == 10 else 20 + index,
                    }
                )
                for observation in range(2):
                    geometry_rows.append(
                        {
                            "mask_method": "sam2_video_box_prompt_v1",
                            "physical_berry_id": berry_id,
                            "slice_width_px": 3,
                            "depth_statistic": "percentile_95",
                            "slice_integration_status": "ok",
                            "unit_alpha_volume_cm3": 2 + index + observation,
                            "confidence": 0.5 + 0.1 * observation,
                        }
                    )
            for path, rows in (
                (geometry, geometry_rows),
                (measurements, measurement_rows),
            ):
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            result = run_experiment(
                geometry,
                measurements,
                output,
                sample_parameter_pairs(2, 5, 0.5, 1.5, 1.0, 2.5),
                slice_widths=(3.0,),
                depth_statistics=("percentile_95",),
                track_aggregations=("mean", "median", "confidence_weighted_mean"),
            )
            self.assertEqual(result["candidate_count"], 6)
            self.assertEqual(result["candidate_prediction_count"], 66)
            with (output / "all_candidate_per_berry_predictions.csv").open(
                newline="", encoding="utf-8"
            ) as file:
                self.assertEqual(len(list(csv.DictReader(file))), 66)


if __name__ == "__main__":
    unittest.main()
