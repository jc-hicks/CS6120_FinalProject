"""Run with: python3 -m unittest discover tests, or run this file directly.

Covers the metrics only, so it runs without torch or the model download.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.sentiment import LABELS, scores


class ScoresTests(unittest.TestCase):
    def test_matches_hand_computed_metrics(self):
        gold = ["negative", "negative", "neutral", "positive", "positive", "positive"]
        predicted = ["negative", "neutral", "neutral", "positive", "positive", "negative"]
        s = scores(gold, predicted)
        self.assertAlmostEqual(s.accuracy, 4 / 6)
        # negative: 1 correct of 2 predicted, 1 correct of 2 gold.
        self.assertAlmostEqual(s.per_label["negative"]["precision"], 0.5)
        self.assertAlmostEqual(s.per_label["negative"]["recall"], 0.5)
        # neutral: 1 correct of 2 predicted, 1 of 1 gold, so F1 = 2/3.
        self.assertAlmostEqual(s.per_label["neutral"]["f1"], 2 / 3)
        # positive: 2 of 2 predicted, 2 of 3 gold, so F1 = 0.8.
        self.assertAlmostEqual(s.per_label["positive"]["f1"], 0.8)
        self.assertAlmostEqual(s.macro_f1, (0.5 + 2 / 3 + 0.8) / 3)
        self.assertEqual(s.confusion["positive"]["negative"], 1)
        self.assertEqual(s.per_label["positive"]["support"], 3)

    def test_label_never_predicted_scores_zero_without_dividing_by_zero(self):
        s = scores(["neutral", "positive"], ["positive", "positive"])
        self.assertEqual(s.per_label["neutral"]["precision"], 0.0)
        self.assertEqual(s.per_label["neutral"]["f1"], 0.0)
        self.assertEqual(s.per_label["negative"]["support"], 0)

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            scores(["neutral"], ["neutral", "positive"])

    def test_labels_match_nusax(self):
        self.assertEqual(LABELS, ("negative", "neutral", "positive"))


if __name__ == "__main__":
    unittest.main()
