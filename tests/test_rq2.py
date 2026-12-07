"""Tests for RQ2's masks. Run with: python3 -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.words import GROUPS, LOCAL_ONLY, NAME, NEAR_COGNATE, SHARED, Word
from rq2.checks import copies, delete_copies, keep_pairs, verbatim
from rq2.masks import MASK, build, choose, mask, rng_for
from rq2.translate import UNMASKED, baseline_jobs, jobs


def word(text, index, label, start=0):
    return Word(text, start, start + len(text), index, label, None, 0.0)


class ChooseTests(unittest.TestCase):
    def test_control_is_outside_the_group_and_matched_on_length(self):
        words = [word("abcd", 0, SHARED), word("xyz", 1, LOCAL_ONLY), word("longerword", 2, LOCAL_ONLY)]
        choice = choose(words, SHARED, rng_for("javanese", 1, SHARED))
        self.assertEqual(choice.target.text, "abcd")
        self.assertEqual(choice.control.text, "xyz")
        self.assertEqual(choice.tolerance, 1)

    def test_nearest_position_wins(self):
        words = [word("aaaa", 0, LOCAL_ONLY), word("bbbb", 1, SHARED), word("cccc", 2, LOCAL_ONLY),
                 word("dddd", 5, LOCAL_ONLY)]
        for seed in range(20):
            choice = choose(words, SHARED, rng_for("javanese", seed, SHARED))
            self.assertIn(choice.control.index, (0, 2))

    def test_wider_tolerance_is_recorded(self):
        words = [word("abcdef", 0, NEAR_COGNATE), word("abcd", 1, SHARED)]
        choice = choose(words, NEAR_COGNATE, rng_for("javanese", 1, NEAR_COGNATE))
        self.assertEqual(choice.tolerance, 2)

    def test_prefers_a_target_matched_at_the_lowest_tolerance(self):
        words = [word("abcdefgh", 0, NEAR_COGNATE), word("abcd", 1, NEAR_COGNATE), word("wxyz", 2, SHARED)]
        for seed in range(20):
            choice = choose(words, NEAR_COGNATE, rng_for("javanese", seed, NEAR_COGNATE))
            self.assertEqual(choice.target.text, "abcd")

    def test_none_without_a_control(self):
        self.assertIsNone(choose([word("abcd", 0, LOCAL_ONLY), word("xy", 1, NAME)], LOCAL_ONLY,
                                 rng_for("javanese", 1, LOCAL_ONLY)))
        self.assertIsNone(choose([word("abcd", 0, LOCAL_ONLY), word("abcdefgh", 1, SHARED)], LOCAL_ONLY,
                                 rng_for("javanese", 1, LOCAL_ONLY)))
        self.assertIsNone(choose([word("abcd", 0, LOCAL_ONLY)], SHARED, rng_for("javanese", 1, SHARED)))


class MaskTests(unittest.TestCase):
    def test_replaces_only_the_word(self):
        self.assertEqual(mask("aku arep mangan.", Word("arep", 4, 8, 1, LOCAL_ONLY, None, 0.0)),
                         f"aku {MASK} mangan.")

    def test_build_on_real_sentences(self):
        rows = build(["javanese", "buginese"], "test")
        self.assertTrue(rows)
        by_key = {}
        for row in rows:
            self.assertEqual(row["source"].count(MASK), 1)
            by_key[(row["language"], row["id"], row["condition"])] = row
        for (language, sentence_id, condition), row in by_key.items():
            if condition in GROUPS:
                control = by_key[(language, sentence_id, condition + "_control")]
                self.assertEqual(row["word_label"], condition)
                self.assertIn(control["word_label"], set(GROUPS) - {condition})
                self.assertLessEqual(abs(len(row["word"]) - len(control["word"])), row["tolerance"])

    def test_build_is_reproducible(self):
        self.assertEqual(build(["ngaju"], "test"), build(["ngaju"], "test"))


class JobTests(unittest.TestCase):
    def test_pilot_keeps_every_condition_of_the_first_sentences(self):
        rows = [{"language": "javanese", "id": i, "condition": c} for i in ("1", "2", "3") for c in ("a", "b")]
        kept = jobs(rows, pilot=2)
        self.assertEqual([(r["id"], r["condition"]) for r in kept],
                         [("1", "a"), ("1", "b"), ("2", "a"), ("2", "b")])

    def test_baseline_only_for_languages_without_one(self):
        masks = build(["javanese", "ngaju"], "test")
        rows = baseline_jobs(masks, have={"ngaju"})
        self.assertTrue(rows)
        self.assertEqual({r["language"] for r in rows}, {"javanese"})
        self.assertEqual({r["condition"] for r in rows}, {UNMASKED})
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertTrue(all("___" not in r["source"] for r in rows))


class CheckTests(unittest.TestCase):
    def test_copies_and_deleting_them(self):
        self.assertTrue(copies("I ___ it."))
        self.assertFalse(copies("I like_it."))
        self.assertEqual(delete_copies("I ___ it ___ ."), "I it.")

    def test_verbatim_matches_whole_words_only(self):
        self.assertTrue(verbatim("Hotel", "the hotel was nice"))
        self.assertFalse(verbatim("hot", "the hotel was nice"))

    def test_keep_pairs_keeps_or_drops_both_halves(self):
        rows = [{"language": "javanese", "id": "1", "condition": c, "translation": t}
                for c, t in (("shared", "a ___"), ("shared_control", "b"), ("local_only", "c"),
                             ("local_only_control", "d"))]
        kept = keep_pairs(rows, lambda m, c: "___" not in m["translation"] + c["translation"])
        self.assertEqual([r["condition"] for r in kept], ["local_only", "local_only_control"])


if __name__ == "__main__":
    unittest.main()
