from __future__ import annotations

from argparse import Namespace
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from weight_estimation_models.attach_density_weight_predictions import (
    run as attach_density_predictions,
)
from weight_estimation_models.multiview_reconstruction.calibrate_volume_scale import (
    run as run_volume_calibration,
)
from weight_estimation_models.multiview_reconstruction.compare_candidates import (
    evaluate_candidate,
)
from weight_estimation_models.multiview_reconstruction.common import (
    repeat_track_rows_to_count,
    select_track_rows,
)
from weight_estimation_models.multiview_reconstruction.run_vggt import preprocess_masks
from weight_estimation_models.multiview_reconstruction.run_sam3d_objects import (
    scale_adjusted_volume,
    scale_xyz,
    summarize_values,
)
from weight_estimation_models.sam2_track_masks import mask_metadata_touches_frame_edge


class TrackViewSelectionTest(unittest.TestCase):
    def test_fragment_coverage_and_temporal_order(self) -> None:
        rows = [
            {"frame_index": str(index), "track_id": "1"}
            for index in range(10)
        ]
        rows += [
            {"frame_index": str(index), "track_id": "2"}
            for index in range(20, 24)
        ]
        selected = select_track_rows(rows, max_views=5)
        self.assertEqual(len(selected), 5)
        self.assertEqual([int(row["frame_index"]) for row in selected], sorted(int(row["frame_index"]) for row in selected))
        self.assertEqual({int(row["track_id"]) for row in selected}, {1, 2})

    def test_rejects_too_few_slots_for_fragments(self) -> None:
        rows = [
            {"frame_index": "1", "track_id": "1"},
            {"frame_index": "2", "track_id": "2"},
        ]
        with self.assertRaises(ValueError):
            select_track_rows(rows, max_views=1)

    def test_evenly_repeats_short_tracks_to_exact_count(self) -> None:
        rows = [
            {"frame_index": str(index), "track_id": "1"}
            for index in range(4)
        ]
        repeated = repeat_track_rows_to_count(rows, target_count=8)
        self.assertEqual(len(repeated), 8)
        self.assertEqual(
            [int(row["frame_index"]) for row in repeated],
            [0, 0, 1, 1, 2, 2, 3, 3],
        )

    def test_repeating_empty_track_fails(self) -> None:
        with self.assertRaises(ValueError):
            repeat_track_rows_to_count([], target_count=8)


class FrameEdgeFilterTest(unittest.TestCase):
    def test_detects_masks_touching_any_frame_edge(self) -> None:
        clean = {"mask_x1": "1", "mask_y1": "2", "mask_x2": "99", "mask_y2": "98"}
        clipped = {**clean, "mask_x1": "0"}
        self.assertFalse(mask_metadata_touches_frame_edge(clean, 100, 100))
        self.assertTrue(mask_metadata_touches_frame_edge(clipped, 100, 100))
        self.assertTrue(mask_metadata_touches_frame_edge(clean, 100, 100, margin_px=2))


class VolumeCalibrationTest(unittest.TestCase):
    def test_zero_intercept_volume_scale(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "summary.csv"
            measurements = root / "measurements.csv"
            output = root / "calibration.json"
            with summary.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["physical_berry_id", "poisson_native_volume"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"physical_berry_id": "a", "poisson_native_volume": 2.0},
                        {"physical_berry_id": "b", "poisson_native_volume": 3.0},
                    ]
                )
            with measurements.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["physical_berry_id", "recorded_volume_ml"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {"physical_berry_id": "a", "recorded_volume_ml": 20.0},
                        {"physical_berry_id": "b", "recorded_volume_ml": 30.0},
                    ]
                )
            result = run_volume_calibration(
                Namespace(
                    volume_summary=str(summary),
                    measurements_csv=str(measurements),
                    output_json=str(output),
                    native_volume_column="poisson_native_volume",
                )
            )
            self.assertAlmostEqual(
                result["volume_multiplier_ml_per_native_unit_cubed"], 10.0
            )
            self.assertAlmostEqual(result["mse_ml2"], 0.0)
            self.assertEqual(json.loads(output.read_text())["berry_count"], 2)

    def test_reports_predictions_without_recorded_volume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "summary.csv"
            measurements = root / "measurements.csv"
            output = root / "calibration.json"
            summary.write_text(
                "physical_berry_id,poisson_native_volume\na,2\nb,3\nc,4\n",
                encoding="utf-8",
            )
            measurements.write_text(
                "physical_berry_id,recorded_volume_ml\na,20\nb,30\nc,\n",
                encoding="utf-8",
            )
            result = run_volume_calibration(
                Namespace(
                    volume_summary=str(summary),
                    measurements_csv=str(measurements),
                    output_json=str(output),
                    native_volume_column="poisson_native_volume",
                )
            )
            self.assertEqual(result["berry_count"], 2)
            self.assertEqual(result["prediction_berry_count"], 3)
            self.assertEqual(result["predictions"][2]["fitted_volume_ml"], 40.0)


class DensityWeightPredictionTest(unittest.TestCase):
    def test_fixed_density_weight_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.csv"
            measurements = root / "measurements.csv"
            output = root / "output.csv"
            predictions.write_text(
                "physical_berry_id,predicted_volume_ml\na,20\n", encoding="utf-8"
            )
            measurements.write_text(
                "physical_berry_id,recorded_volume_ml,recorded_weight_g\na,19,18\n",
                encoding="utf-8",
            )
            result = attach_density_predictions(
                Namespace(
                    volume_predictions=str(predictions),
                    predicted_volume_column="predicted_volume_ml",
                    measurements_csv=str(measurements),
                    output_csv=str(output),
                    pipeline="test",
                    density_g_per_ml=0.9,
                )
            )
            with output.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(float(rows[0]["predicted_weight_g"]), 18.0)
            self.assertAlmostEqual(result["weight_g_mae"], 0.0)


class CandidateComparisonTest(unittest.TestCase):
    def test_independent_scale_and_coverage_aware_metrics(self) -> None:
        rows = [
            {"physical_berry_id": "a", "poisson_native_volume": "2"},
            {"physical_berry_id": "b", "poisson_native_volume": "3"},
            {"physical_berry_id": "c", "poisson_native_volume": "4"},
        ]
        metrics, details = evaluate_candidate(
            "vggt",
            rows,
            "poisson_native_volume",
            ["a", "b", "c"],
            {"a": 20.0, "b": 30.0},
        )
        self.assertAlmostEqual(
            metrics["volume_multiplier_ml_per_native_unit_cubed"], 10.0
        )
        self.assertAlmostEqual(metrics["mse_ml2"], 0.0)
        self.assertTrue(metrics["eligible_for_primary_ranking"])
        self.assertEqual(details[2]["status"], "no_ground_truth_volume")

    def test_missing_reconstruction_reduces_coverage(self) -> None:
        rows = [{"physical_berry_id": "a", "poisson_native_volume": "2"}]
        metrics, details = evaluate_candidate(
            "mast3r_slam",
            rows,
            "poisson_native_volume",
            ["a", "b"],
            {"a": 20.0, "b": 30.0},
        )
        self.assertFalse(metrics["eligible_for_primary_ranking"])
        self.assertEqual(metrics["measured_volume_coverage_rate"], 0.0)
        self.assertEqual(details[1]["status"], "missing_reconstruction")


class VggtMaskPreprocessingTest(unittest.TestCase):
    def test_padding_remains_background(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            mask = np.zeros((50, 100), dtype=np.uint8)
            mask[20:30, 40:60] = 255
            Image.fromarray(mask).save(path)
            output = preprocess_masks([str(path)], target_height=518, target_width=518)
            self.assertEqual(output.shape, (1, 518, 518))
            self.assertTrue(output.any())
            self.assertFalse(output[0, 0, 0])
            self.assertFalse(output[0, -1, -1])


class Sam3dAggregationTest(unittest.TestCase):
    def test_scale_adjusted_volume_uses_scale_determinant(self) -> None:
        self.assertEqual(scale_xyz(np.asarray([[2.0, 3.0, 4.0]])), [2.0, 3.0, 4.0])
        self.assertAlmostEqual(scale_adjusted_volume(5.0, [2.0, 3.0, 4.0]), 120.0)

    def test_summary_reports_median_and_trimmed_mean(self) -> None:
        summary = summarize_values([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertEqual(summary["count"], 5)
        self.assertEqual(summary["median"], 3.0)
        self.assertEqual(summary["trimmed_mean_20pct"], 3.0)


if __name__ == "__main__":
    unittest.main()
