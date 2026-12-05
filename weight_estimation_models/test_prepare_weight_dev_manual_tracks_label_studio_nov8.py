from __future__ import annotations

import unittest
import xml.etree.ElementTree as ET

from weight_estimation_models.prepare_weight_dev_manual_tracks_label_studio_nov8 import (
    MISSING_IDS,
    REPLACEMENT_IDS,
    TARGET_PHYSICAL_BERRY_IDS,
    label_config,
)


class WeightDevManualTracksLabelStudioTests(unittest.TestCase):
    def test_target_ids_cover_missing_and_replacement_identities(self) -> None:
        targets = set(TARGET_PHYSICAL_BERRY_IDS)
        self.assertTrue(MISSING_IDS.issubset(targets))
        self.assertTrue(REPLACEMENT_IDS.issubset(targets))
        self.assertEqual(len(targets), 16)

    def test_label_config_has_one_label_per_target_identity(self) -> None:
        root = ET.fromstring(label_config(29.997))
        values = [element.attrib["value"] for element in root.findall(".//Label")]
        self.assertEqual(
            values,
            [f"berry_{berry_id:03d}" for berry_id in TARGET_PHYSICAL_BERRY_IDS],
        )
        self.assertEqual(len(root.findall(".//Video")), 1)
        self.assertEqual(len(root.findall(".//VideoRectangle")), 1)


if __name__ == "__main__":
    unittest.main()
