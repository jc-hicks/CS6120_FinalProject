"""Tests for the RQ2 word labeler. Run with: python3 -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.data import LOCAL_LANGUAGES, load_sentences
from neighbor.words import (
    LABELS,
    LOCAL_ONLY,
    NAME,
    NEAR_COGNATE,
    NUMBER,
    SHARED,
    is_near_cognate,
    label_sentence,
    similarity,
    tokenize,
)


def labels(local, indonesian, english=None):
    return {w.text: w.label for w in label_sentence(local, indonesian, english)}


class TokenizeTests(unittest.TestCase):
    def test_keeps_hyphens_and_glottal_stops(self):
        words = [w for w, _, _ in tokenize("anre-anre pera', mega!")]
        self.assertEqual(words, ["anre-anre", "pera'", "mega"])

    def test_skips_lone_apostrophes(self):
        self.assertEqual([w for w, _, _ in tokenize("a ' b")], ["a", "b"])

    def test_offsets_point_into_the_sentence(self):
        sentence = "Iya bener, deknen lagi jaga warung."
        for word, start, end in tokenize(sentence):
            self.assertEqual(sentence[start:end], word)


class SimilarityTests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(similarity("warung", "warung"), 1.0)
        self.assertEqual(similarity("abc", "xyz"), 0.0)

    def test_real_cognates_pass(self):
        for local, indonesian in [("kampuang", "kampung"), ("pelayanane", "pelayanan"),
                                  ("restorang", "restoran"), ("sangaik", "sangat"),
                                  ("suko", "suka")]:
            self.assertTrue(is_near_cognate(local, indonesian), (local, indonesian))

    def test_short_words_need_a_shared_start(self):
        # One edit apart, but unrelated: Balinese "kada" (not) and Javanese "kaya" (like).
        self.assertFalse(is_near_cognate("kada", "rada"))
        self.assertFalse(is_near_cognate("kaya", "saya"))

    def test_very_short_words_are_never_cognates(self):
        self.assertFalse(is_near_cognate("lan", "dan"))

    def test_distant_words_fail(self):
        self.assertFalse(is_near_cognate("aku", "saya"))


class LabelTests(unittest.TestCase):
    def test_javanese_example(self):
        got = labels("Iya bener, deknen lagi jaga warung.",
                     "Iya benar, dia sedang jaga warung.")
        self.assertEqual(got["Iya"], SHARED)          # case is ignored
        self.assertEqual(got["warung"], SHARED)
        self.assertEqual(got["bener"], NEAR_COGNATE)  # benar
        self.assertEqual(got["deknen"], LOCAL_ONLY)

    def test_names_come_from_english_capitals(self):
        got = labels("Aku seneng ning Bandung", "Saya senang di Bandung",
                     "I like it in Bandung")
        self.assertEqual(got["Bandung"], NAME)
        self.assertNotEqual(got["Aku"], NAME)

    def test_name_must_appear_in_indonesian(self):
        # Buginese "i" matches English "I" but is not in the Indonesian sentence.
        got = labels("makkokkoe i", "sekarang", "I am here now")
        self.assertEqual(got["i"], LOCAL_ONLY)

    def test_falls_back_to_indonesian_capitals_without_english(self):
        got = labels("lunga menyang Jakarta", "pergi ke Jakarta")
        self.assertEqual(got["Jakarta"], NAME)

    def test_numbers(self):
        got = labels("regane 50rb", "harganya 50rb")
        self.assertEqual(got["50rb"], NUMBER)


class CorpusTests(unittest.TestCase):
    def test_every_test_word_gets_a_valid_label(self):
        for row in load_sentences("test"):
            for language in LOCAL_LANGUAGES:
                if language not in row.text:
                    continue
                words = label_sentence(row.text[language], row.text["indonesian"],
                                       row.text.get("english"))
                self.assertTrue(words, (language, row.id))
                self.assertEqual([w.index for w in words], list(range(len(words))))
                for w in words:
                    self.assertIn(w.label, LABELS)
                    self.assertEqual(row.text[language][w.start:w.end], w.text)


if __name__ == "__main__":
    unittest.main()
