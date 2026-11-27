"""Run with: python3 -m unittest discover tests, or run this file directly.

Covers prompts and bookkeeping only, so it runs without torch or the model.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.data import LANGUAGES
from neighbor.translation import FEW_SHOT_PATH, LANGUAGE_NAMES, build_prompt, first_line, load_few_shot
from rq3.translate import CONDITIONS, FIELDS, already_done, jobs, key


class PromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shots = load_few_shot()

    def test_few_shot_follows_the_file_order_and_has_every_language(self):
        with open(FEW_SHOT_PATH, newline="") as f:
            ids = [int(row["id"]) for row in csv.DictReader(f)]
        self.assertEqual([s.id for s in self.shots], ids)
        for shot in self.shots:
            self.assertEqual(set(shot.text), set(LANGUAGES))

    def test_prompt_shape(self):
        prompt = build_prompt("toba_batak", "Naeng muruk tu Indosat!", self.shots)
        lines = prompt.split("\n")
        self.assertEqual(lines[0], "Translate the following sentences from Toba Batak to English.")
        self.assertEqual(lines[2], f"Toba Batak: {self.shots[0].text['toba_batak']}")
        self.assertEqual(lines[3], f"English: {self.shots[0].text['english']}")
        self.assertEqual(lines[-2:], ["Toba Batak: Naeng muruk tu Indosat!", "English:"])
        self.assertEqual(sum(line.startswith("English: ") for line in lines), len(self.shots))

    def test_every_language_has_a_name(self):
        self.assertEqual(set(LANGUAGE_NAMES), set(LANGUAGES))

    def test_rejects_multi_line_source(self):
        with self.assertRaises(ValueError):
            build_prompt("balinese", "one\ntwo", self.shots)


class FirstLineTests(unittest.TestCase):
    def test_takes_the_first_line_stripped(self):
        t = first_line(" I never feared failure.\n\nBalinese: ...")
        self.assertEqual((t.text, t.stopped), ("I never feared failure.", True))

    def test_marks_unfinished_lines(self):
        self.assertFalse(first_line(" and so on and so on").stopped)


class JobTests(unittest.TestCase):
    variants = [
        {"language": lang, "id": str(i), "split": "test", "label": "neutral",
         "original": f"o{i}", "indonesian": f"i{i}", "english": f"e{i}"}
        for lang in ("balinese", "ngaju") for i in range(3)
    ]

    def test_three_versions_per_sentence(self):
        result = jobs(self.variants)
        self.assertEqual(len(result), 6 * len(CONDITIONS))
        self.assertEqual([j["source"] for j in result[:3]], ["o0", "i0", "e0"])

    def test_pilot_keeps_the_first_sentences_of_each_language(self):
        result = jobs(self.variants, pilot=2)
        self.assertEqual({(j["language"], j["id"]) for j in result},
                         {("balinese", "0"), ("balinese", "1"), ("ngaju", "0"), ("ngaju", "1")})

    def test_resume_reads_finished_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.csv"
            self.assertEqual(already_done(path), set())
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerow({**jobs(self.variants)[0], "translation": "x", "stopped": 1})
            self.assertEqual(already_done(path), {key(jobs(self.variants)[0])})


if __name__ == "__main__":
    unittest.main()
