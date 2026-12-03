"""Run with: python3 -m unittest discover tests, or run this file directly.

The chrF++ tests are skipped without ``sacrebleu``.
"""

import importlib.util
import math
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor import stats

HAS_SACREBLEU = importlib.util.find_spec("sacrebleu") is not None


class CountTests(unittest.TestCase):
    def test_wilson_interval(self):
        low, high = stats.wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.2775, places=4)
        low, high = stats.wilson(5, 10)
        self.assertAlmostEqual(low + high, 1.0)   # symmetric around one half
        self.assertEqual(stats.wilson(0, 0), (0.0, 0.0))

    def test_mcnemar_exact(self):
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(stats.mcnemar_exact(3, 3), 1.0)
        self.assertAlmostEqual(stats.mcnemar_exact(6, 0), 2 / 64)   # two-sided 2 * 0.5**6
        self.assertAlmostEqual(stats.mcnemar_exact(1, 9), stats.mcnemar_exact(9, 1))

    def test_paired_proportion_difference(self):
        # RQ3 before the sentiment-word review: 16 vs 15 of 120 flips.
        e = stats.paired_proportion_difference(16, 15, 120)
        self.assertAlmostEqual(100 * e.value, 0.83, places=2)
        self.assertAlmostEqual(100 * e.low, -8.3, places=1)
        self.assertAlmostEqual(100 * e.high, 9.9, places=1)
        self.assertEqual(e.p, stats.mcnemar_exact(16, 15))

    def test_fisher_exact(self):
        self.assertAlmostEqual(stats.fisher_exact(3, 1, 1, 3), 0.4857, places=4)   # the tea-tasting table
        self.assertAlmostEqual(stats.fisher_exact(1, 3, 3, 1), stats.fisher_exact(3, 1, 1, 3))
        self.assertAlmostEqual(stats.fisher_exact(2, 2, 2, 2), 1.0)
        # RQ3, Minangkabau before the review: 5/44 lost flipped against 0/68 carried.
        self.assertAlmostEqual(stats.fisher_exact(5, 39, 0, 68), 0.0081, places=4)

    def test_holm(self):
        self.assertEqual(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(stats.holm([0.5, None, 0.9]), [1.0, None, 1.0])
        self.assertEqual(stats.holm([]), [])


class RankTests(unittest.TestCase):
    def test_spearman(self):
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        # Ties take their average rank: ranks (1, 2.5, 2.5, 4) against (1, 2, 3, 4).
        self.assertAlmostEqual(stats.spearman([1, 2, 2, 3], [1, 2, 3, 4]), 4.5 / math.sqrt(4.5 * 5))
        self.assertTrue(math.isnan(stats.spearman([1, 1, 1], [1, 2, 3])))

    def test_exact_permutation_p(self):
        # Only the identity and the reversal reach |rho| = 1 among 5! orderings.
        r = stats.rank_correlation([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        self.assertEqual(r.value, 1.0)
        self.assertAlmostEqual(r.p, 2 / 120)
        self.assertEqual(stats.rank_correlation([1, 2, 3], [5, 5, 5]).p, None)

    def test_monte_carlo_beyond_exact_max(self):
        x = list(range(12))
        r = stats.rank_correlation(x, x, permutations=2000)
        self.assertEqual(r.p, 1 / 2001)   # nothing but the observed order reaches rho = 1
        self.assertEqual(r, stats.rank_correlation(x, x, permutations=2000))


class BootstrapTests(unittest.TestCase):
    def test_estimate_and_interval(self):
        values = np.arange(100, dtype=float)
        e = stats.bootstrap(lambda idx: values[idx].mean(), 100, resamples=2000)
        self.assertEqual(e.value, 49.5)
        self.assertLess(e.low, 49.5)
        self.assertGreater(e.high, 49.5)
        self.assertIsNone(e.p)
        self.assertEqual(e, stats.bootstrap(lambda idx: values[idx].mean(), 100, resamples=2000))

    def test_strata_keep_their_sizes(self):
        strata = ["a"] * 3 + ["b"] * 7
        seen = []

        def statistic(idx):
            seen.append(Counter(strata[i] for i in idx))
            return 0.0

        stats.bootstrap(statistic, 10, strata=strata, resamples=50)
        self.assertTrue(all(c == Counter(a=3, b=7) for c in seen))

    def test_clusters_move_together(self):
        clusters = [0, 0, 1, 1, 2, 2]   # e.g. one sentence in two languages
        seen = []

        def statistic(idx):
            seen.append(Counter(idx.tolist()))
            return 0.0

        stats.bootstrap(statistic, 6, clusters=clusters, resamples=50)
        for counts in seen[1:]:
            for first in (0, 2, 4):
                self.assertEqual(counts[first], counts[first + 1])

    def test_clusters_must_lie_within_a_stratum(self):
        with self.assertRaises(ValueError):
            stats.bootstrap(lambda idx: 0.0, 2, strata=["a", "b"], clusters=[1, 1])

    def test_several_statistics_share_resamples(self):
        values = np.arange(20, dtype=float)
        e = stats.bootstrap(lambda idx: {"mean": values[idx].mean(), "double": 2 * values[idx].mean()},
                            20, resamples=500)
        self.assertAlmostEqual(e["double"].low, 2 * e["mean"].low)
        self.assertAlmostEqual(e["double"].high, 2 * e["mean"].high)

    def test_paired_bootstrap(self):
        a = np.linspace(0, 1, 50)
        e = stats.paired_bootstrap(a + 1, a, resamples=500)
        self.assertEqual((e.value, e.low, e.high), (1.0, 1.0, 1.0))
        self.assertAlmostEqual(e.p, 2 / 501)
        same = stats.paired_bootstrap(a, a, resamples=500)
        self.assertEqual((same.value, same.p), (0.0, 1.0))


@unittest.skipUnless(HAS_SACREBLEU, "needs sacrebleu")
class ChrfTests(unittest.TestCase):
    REFS = ["The food was great.", "I really hate this place.", "Nothing here.", "The room was clean."]
    GOOD = ["The food was great.", "I hate this place.", "Nothing here.", "The room is clean."]
    BAD = ["The food.", "this place", "", "room"]

    def test_summed_statistics_give_the_corpus_score(self):
        from sacrebleu.metrics import CHRF

        s, score = stats.chrf_statistics(self.GOOD, self.REFS)
        self.assertEqual(s.shape[0], 4)
        self.assertAlmostEqual(score(s.sum(0)), CHRF(word_order=2).corpus_score(self.GOOD, [self.REFS]).score)

    def test_masking_effect(self):
        m = stats.masking_effect(self.REFS, self.GOOD, self.BAD, self.GOOD, resamples=300)
        self.assertGreater(m.drop.value, 0)
        self.assertEqual(m.control_drop.value, 0.0)
        self.assertAlmostEqual(m.effect.value, m.drop.value - m.control_drop.value)
        self.assertAlmostEqual(m.effect.value, m.control - m.masked)
        same = stats.masking_effect(self.REFS, self.GOOD, self.BAD, self.BAD, resamples=300)
        self.assertEqual((same.effect.value, same.effect.p), (0.0, 1.0))

    def test_masking_table_pairs_sentences_and_pools_languages(self):
        refs = {str(i): r for i, r in enumerate(self.REFS)}
        rows = []
        for language in ("ngaju", "buginese"):
            for i in range(4):
                rows.append({"language": language, "id": str(i), "translation": self.GOOD[i]})   # no condition: unmasked
                rows.append({"language": language, "id": str(i), "condition": "shared", "translation": self.BAD[i]})
                if i < 3:   # sentence 3 has no control, so it is left out
                    rows.append({"language": language, "id": str(i), "condition": "shared_control",
                                 "translation": self.GOOD[i]})
        table = stats.masking_table(rows, refs, resamples=200)
        self.assertEqual([(r["language"], r["sentences"]) for r in table],
                         [("buginese", 3), ("ngaju", 3), ("all", 6)])
        self.assertIsNone(table[-1]["effect p, holm"])
        self.assertGreaterEqual(table[0]["effect p, holm"], table[0]["effect p"])

    def test_masking_table_rejects_duplicates(self):
        row = {"language": "ngaju", "id": "0", "condition": "shared", "translation": "x"}
        with self.assertRaises(ValueError):
            stats.masking_table([row, row], {"0": "x"})


if __name__ == "__main__":
    unittest.main()
