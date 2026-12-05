from __future__ import annotations

import unittest

from weight_estimation_models.validate_field_weight_collection import validate


def measurement(berry_id: str, *, split: str = "dev", group: str = "video_a") -> dict[str, str]:
    return {
        "physical_berry_id": berry_id,
        "collection_session_id": "session_a",
        "split_group_id": group,
        "measurement_order": "1",
        "recorded_weight_g": "22.5",
        "recorded_volume_ml": "24.0",
        "volume_measurement_status": "measured",
        "video_id": "video_a",
        "ripeness_notes": "ripe",
        "quality_notes": "",
        "measurement_notes": "",
        "split": split,
    }


def session() -> dict[str, str]:
    return {
        "collection_session_id": "session_a",
        "collection_date": "2026-10-24",
        "farm_id": "farm_a",
        "field_block": "block_a",
        "row_id": "row_a",
        "device": "phone",
        "video_id": "video_a",
        "capture_mode": "SDR",
        "fps": "30",
        "resolution": "3840x2160",
        "notes": "",
    }


def track(berry_id: str, track_id: str = "42") -> dict[str, str]:
    return {
        "physical_berry_id": berry_id,
        "video_id": "video_a",
        "track_id": track_id,
        "track_label": f"ID{track_id}",
        "match_status": "matched",
        "match_notes": "",
    }


class FieldCollectionValidationTests(unittest.TestCase):
    def test_valid_collection(self) -> None:
        result = validate([measurement("berry_1")], [session()], [track("berry_1")])
        self.assertTrue(result["valid"])
        self.assertEqual(result["physical_berry_count"], 1)
        self.assertEqual(result["matched_physical_berry_count"], 1)

    def test_detects_split_leakage_and_reused_track(self) -> None:
        measurements = [
            measurement("berry_1", split="dev", group="shared"),
            measurement("berry_2", split="test", group="shared"),
        ]
        tracks = [track("berry_1"), track("berry_2")]
        result = validate(measurements, [session()], tracks)
        self.assertFalse(result["valid"])
        errors = "\n".join(result["errors"])
        self.assertIn("spans splits", errors)
        self.assertIn("track assigned more than once", errors)

    def test_missing_volume_is_blank(self) -> None:
        row = measurement("berry_1")
        row["volume_measurement_status"] = "not_taken"
        row["recorded_volume_ml"] = ""
        result = validate([row], [session()], [track("berry_1")])
        self.assertTrue(result["valid"])
        self.assertEqual(result["measured_volume_count"], 0)


if __name__ == "__main__":
    unittest.main()
