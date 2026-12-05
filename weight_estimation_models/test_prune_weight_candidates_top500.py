from __future__ import annotations

import unittest

from weight_estimation_models.prune_weight_candidates_top500 import rank_candidates


class PruneWeightCandidatesTop500Tests(unittest.TestCase):
    def _predictions(self, predicted: float) -> list[dict[str, str]]:
        return [
            {
                "recorded_weight_g": "20.0",
                "predicted_weight_g": str(predicted),
            }
            for _ in range(11)
        ]

    def test_ranking_uses_mean_huber_loss_and_lower_is_better(self) -> None:
        ranked = rank_candidates(
            ["large", "exact", "small"],
            {
                "large": self._predictions(30.0),
                "exact": self._predictions(20.0),
                "small": self._predictions(23.0),
            },
        )
        self.assertEqual([row["candidate_id"] for row in ranked], ["exact", "small", "large"])
        self.assertEqual([row["weight_huber_rank"] for row in ranked], [1, 2, 3])
        self.assertAlmostEqual(ranked[1]["weight_huber_loss"], 4.5)
        self.assertAlmostEqual(ranked[2]["weight_huber_loss"], 37.5)

    def test_ranking_breaks_equal_loss_ties_by_candidate_id(self) -> None:
        ranked = rank_candidates(
            ["candidate_b", "candidate_a"],
            {
                "candidate_a": self._predictions(21.0),
                "candidate_b": self._predictions(19.0),
            },
        )
        self.assertEqual(
            [row["candidate_id"] for row in ranked],
            ["candidate_a", "candidate_b"],
        )

    def test_ranking_rejects_incomplete_candidate_predictions(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Expected 11 predictions"):
            rank_candidates(
                ["incomplete"],
                {"incomplete": self._predictions(20.0)[:10]},
            )


if __name__ == "__main__":
    unittest.main()
