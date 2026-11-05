"""Run with: python3 -m unittest discover tests, or run this file directly."""

import csv
import sys
import unittest
from collections import Counter
from pathlib import Path

# Running this file directly puts tests/ on the path instead of the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.data import (
    DATA_DIR,
    FLAGGED,
    LANGUAGES,
    LOCAL_LANGUAGES,
    SPLITS,
    _clean_lexicon_cell,
    load_lexicon,
    load_sentences,
)


def read_sentiment(language, split):
    path = DATA_DIR / "sentiment" / language / f"{split}.csv"
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class SentenceTests(unittest.TestCase):
    def test_official_split_sizes_are_disjoint_and_cover_the_corpus(self):
        rows = load_sentences(drop_flagged=False)
        self.assertEqual(
            Counter(row.split for row in rows),
            {"train": 500, "valid": 100, "test": 400},
        )
        self.assertEqual(sorted(row.id for row in rows), list(range(1000)))

    def test_ids_and_labels_agree_with_every_sentiment_file(self):
        expected = {row.id: row for row in load_sentences(drop_flagged=False)}
        for language in LANGUAGES:
            for split in SPLITS:
                for raw in read_sentiment(language, split):
                    row = expected[int(raw["id"])]
                    self.assertEqual(row.split, split)
                    self.assertEqual(row.label, raw["label"], (language, raw["id"]))

    def test_text_agrees_with_sentiment_files_except_known_banjarese_row(self):
        expected = {row.id: row for row in load_sentences(drop_flagged=False)}
        differing = {
            (language, int(raw["id"]))
            for language in LANGUAGES
            for split in SPLITS
            for raw in read_sentiment(language, split)
            if " ".join(raw["text"].split()) != expected[int(raw["id"])].text[language]
        }
        self.assertEqual(differing, {("banjarese", 256)})

    def test_flagged_cells_are_dropped_and_only_those(self):
        for row in load_sentences():
            expected = {
                language
                for language in LANGUAGES
                if row.id not in FLAGGED.get(language, {})
            }
            self.assertEqual(set(row.text), expected, row.id)

    def test_languages_filter_keeps_only_rows_usable_in_all_of_them(self):
        rows = load_sentences("test", languages=("ngaju", "english"))
        for row in rows:
            self.assertEqual(set(row.text), {"ngaju", "english"})
            self.assertNotIn(row.id, FLAGGED["ngaju"])
            self.assertNotIn(row.id, FLAGGED["english"])
        all_test = load_sentences("test", drop_flagged=False)
        bad = set(FLAGGED["ngaju"]) | set(FLAGGED["english"])
        self.assertEqual(len(rows), sum(row.id not in bad for row in all_test))

    def test_single_language_string_is_accepted(self):
        self.assertEqual(set(load_sentences("valid", "javanese")[0].text), {"javanese"})

    def test_no_spreadsheet_errors_or_stray_whitespace_reach_callers(self):
        for row in load_sentences():
            for text in row.text.values():
                self.assertNotIn("#ERROR", text)
                self.assertEqual(text, " ".join(text.split()))
                self.assertTrue(text)

    def test_real_words_that_look_like_missing_values_survive(self):
        minangkabau = load_sentences("train", "minangkabau")
        self.assertTrue(any(" nan " in row.text["minangkabau"] for row in minangkabau))

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            load_sentences("dev")
        with self.assertRaises(ValueError):
            load_sentences(languages=("klingon",))


class LexiconTests(unittest.TestCase):
    def test_cell_cleaning(self):
        cases = {
            "kesel (lelah)": ["kesel"],
            'baimbai ("lakasi makan baimbai" = "cepetan makan bersama"': ["baimbai"],
            '(jika badass yg bermakna bajingan disebut "tambuk" )': [],
            'maaf saya beri keterangan disini : "bagi" dalam makna': [],
            '"nyaman juga berarti enak"': [],
            "posa/posi": ["posa", "posi"],
            "sabana, sangaik": ["sabana", "sangaik"],
            "dunynya.": ["dunynya"],
            "bulâ": ["bula"],
            "-": [],
            " ": [],
            "ngangkat anak": ["ngangkat anak"],
        }
        for cell, expected in cases.items():
            self.assertEqual(_clean_lexicon_cell(cell), expected, cell)

    def test_every_language_loads_all_headwords_with_english(self):
        for language in LOCAL_LANGUAGES:
            entries = load_lexicon(language)
            self.assertEqual(len({entry.indonesian for entry in entries}), 477)
            self.assertTrue(all(entry.english for entry in entries))
            pairs = [(entry.local, entry.indonesian) for entry in entries]
            self.assertEqual(len(pairs), len(set(pairs)), language)

    def test_forms_are_clean(self):
        for language in LOCAL_LANGUAGES:
            for entry in load_lexicon(language):
                self.assertTrue(entry.local.isascii(), entry)
                self.assertNotRegex(entry.local, r'[()":=,/]|^-$', entry)

    def test_join_through_indonesian(self):
        abu = [e for e in load_lexicon("javanese") if e.indonesian == "abu"]
        self.assertEqual([e.local for e in abu], ["awu"])
        self.assertIn("ash", abu[0].english)

    def test_real_word_na_survives(self):
        forms = {(e.indonesian, e.local) for e in load_lexicon("toba_batak")}
        self.assertIn(("beri", "na"), forms)

    def test_rejects_non_local_language(self):
        with self.assertRaises(ValueError):
            load_lexicon("english")


if __name__ == "__main__":
    unittest.main()
