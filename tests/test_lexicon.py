"""Run with: python3 -m unittest discover tests, or run this file directly."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.data import LexiconEntry, load_lexicon, load_sentences
from neighbor.lexicon import (
    LOCAL_ONLY,
    NEAR_COGNATE,
    SHARED,
    LexiconIndex,
    contains,
    group,
    is_local_only,
    similarity,
    tokenize,
)


def entry(local, indonesian, *english):
    return LexiconEntry(local, indonesian, english)


class TokenizeTests(unittest.TestCase):
    def test_keeps_hyphens_and_glottal_apostrophes_and_drops_punctuation(self):
        self.assertEqual(
            tokenize("Ladde' makanja', baik-baik saja!"),
            ["ladde'", "makanja'", "baik-baik", "saja"],
        )

    def test_lowercases_and_folds_diacritics(self):
        self.assertEqual(tokenize("Bulâ ENGKO’"), ["bula", "engko'"])


class SimilarityTests(unittest.TestCase):
    def test_normalized_edit_similarity(self):
        self.assertEqual(similarity("kecewa", "kecewa"), 1.0)
        self.assertAlmostEqual(similarity("kuciwa", "kecewa"), 4 / 6)
        self.assertEqual(similarity("", "abc"), 0.0)


class GroupTests(unittest.TestCase):
    def test_shared_near_cognate_and_local_only(self):
        indonesian = tokenize("Makanannya enak tapi saya kecewa")
        self.assertEqual(group(["enak"], indonesian), SHARED)
        # RQ2's rule: similarity of at least 0.67 to the closest Indonesian word.
        self.assertEqual(group(["kacewa"], indonesian), NEAR_COGNATE)  # 5/6
        self.assertEqual(group(["kuciwa"], indonesian), LOCAL_ONLY)  # 4/6
        self.assertEqual(group(["nguciwani"], indonesian), LOCAL_ONLY)

    def test_short_words_must_share_first_two_letters(self):
        # Balinese "kada" is 0.75 similar to "rada" but unrelated.
        self.assertEqual(group(["kada"], tokenize("rada mahal")), LOCAL_ONLY)
        self.assertEqual(group(["tulong"], tokenize("tolong")), NEAR_COGNATE)

    def test_agrees_with_rq2_labeler(self):
        from neighbor.words import label_sentence

        local, indonesian = "kada tulong kuciwa enak", "rada tolong kecewa enak"
        rq2 = [w.label.replace("_", "-") for w in label_sentence(local, indonesian)]
        rq3 = [group([word], tokenize(indonesian)) for word in tokenize(local)]
        self.assertEqual(rq3, rq2)

    def test_multi_word_form_is_local_only_if_any_word_is(self):
        indonesian = tokenize("tidak senang")
        self.assertEqual(group(["tidak", "senang"], indonesian), SHARED)
        self.assertEqual(group(["ora", "senang"], indonesian), LOCAL_ONLY)


class LexiconIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = LexiconIndex([
            entry("apik", "bagus", "good"),
            entry("apik", "baik", "fine"),
            entry("apik tenan", "luar biasa", "amazing"),
            entry("aku", "aku", "i"),
        ])

    def test_prefers_longest_form_and_does_not_overlap(self):
        matches = self.index.find(tokenize("Panggonane apik tenan, apik"))
        self.assertEqual([m.form for m in matches], ["apik tenan", "apik"])
        self.assertEqual((matches[0].start, matches[0].end), (1, 3))

    def test_ambiguous_form_keeps_every_headword(self):
        match = self.index.find(["apik"])[0]
        self.assertEqual(match.headwords, ("bagus", "baik"))
        self.assertEqual(match.english, ("good", "fine"))

    def test_form_identical_to_its_headword_is_never_local_only(self):
        indonesian = tokenize("saya senang")
        aku, apik = self.index.find(["aku", "apik"])
        self.assertEqual(group(aku.tokens, indonesian), LOCAL_ONLY)
        self.assertFalse(is_local_only(aku, indonesian))
        self.assertTrue(is_local_only(apik, indonesian))

    def test_real_sentence_matches_whole_tokens_only(self):
        index = LexiconIndex(load_lexicon("javanese"))
        row = next(r for r in load_sentences("test", ("javanese",)) if r.id == 411)
        tokens = tokenize(row.text["javanese"])
        self.assertIn("nyenengake", tokens)  # Affixed "seneng", not matched.
        self.assertEqual(
            [m.form for m in index.find(tokens)], ["nginep", "ing", "tenan"]
        )


class ContainsTests(unittest.TestCase):
    def test_contiguous_phrase(self):
        self.assertTrue(contains(["sangat", "luar", "biasa"], ["luar", "biasa"]))
        self.assertFalse(contains(["luar", "sangat", "biasa"], ["luar", "biasa"]))
        self.assertFalse(contains(["a"], []))


if __name__ == "__main__":
    unittest.main()
