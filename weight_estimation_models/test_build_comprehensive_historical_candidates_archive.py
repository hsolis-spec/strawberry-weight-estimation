from __future__ import annotations

import unittest

from weight_estimation_models.build_comprehensive_historical_candidates_archive import (
    source_entries,
)


class HistoricalArchiveTests(unittest.TestCase):
    def test_all_five_categories_are_present(self) -> None:
        entries = source_entries()
        self.assertEqual({int(entry["category"]) for entry in entries}, set(range(1, 6)))

    def test_archive_destinations_are_unique(self) -> None:
        destinations = [entry["archive"] for entry in source_entries()]
        self.assertEqual(len(destinations), len(set(destinations)))

    def test_historical_candidate_count_is_evidence_backed(self) -> None:
        total = sum(int(entry["candidate_count"]) for entry in source_entries())
        self.assertEqual(total, 8415)

    def test_pruned_registry_is_not_a_historical_source(self) -> None:
        sources = [entry["source"] for entry in source_entries()]
        self.assertFalse(any("pruned_weight_candidates" in source for source in sources))


if __name__ == "__main__":
    unittest.main()
