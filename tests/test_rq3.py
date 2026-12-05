"""Run with: python3 -m unittest discover tests, or run this file directly.

Tests that need the polarity rule are skipped without ``vaderSentiment``.
"""

import csv
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neighbor.data import LOCAL_LANGUAGES, load_sentences
from neighbor.lexicon import tokenize_spans
from rq3 import LANGUAGES
from rq3.build_inputs import FEW_SHOT_LABELS, FEW_SHOT_WORDS, draw_few_shot, substitute
from rq3.flips import PRIMARY, ROBUSTNESS, flipped
from rq3.sample import Substitute, choose, find_candidates

HAS_VADER = importlib.util.find_spec("vaderSentiment") is not None
ROOT = Path(__file__).resolve().parent.parent


class SubstituteTests(unittest.TestCase):
    def test_replaces_in_place_and_keeps_capitals(self):
        text = "Sebet sajan ningalin pasih ane jani daki dadianga."
        self.assertEqual(
            substitute(text, [(0, 1, "sad"), (6, 7, "filthy")]),
            "Sad sajan ningalin pasih ane jani filthy dadianga.",
        )

    def test_multi_token_run_takes_its_inner_punctuation(self):
        # "cado'-cado'" is two tokens joined by a hyphen.
        self.assertEqual(substitute("yonrang cado'-cado' ri", [(1, 3, "santai")]), "yonrang santai ri")


class CandidateTests(unittest.TestCase):
    def find(self, phrases, text, affix=lambda w, p: w.startswith(p)):
        return find_candidates(phrases, text, tokenize_spans(text), affix)

    def test_exact_places_hide_affixed_ones(self):
        found = self.find(["hate"], "I hate it, they hated it")
        self.assertEqual([(c.text, c.how) for c in found], [("hate", "exact")])

    def test_affixed_place_keeps_the_sentence_form(self):
        found = self.find(["fear"], "I never Feared failure")
        self.assertEqual([(c.text, c.phrase, c.how) for c in found], [("feared", "fear", "affixed")])

    def test_short_phrases_do_not_match_affixed(self):
        self.assertEqual(self.find(["bad"], "a badge"), [])

    def test_choose_prefers_free_then_nearest_place(self):
        found = self.find(["good"], "good food, good place, good price")   # tokens 0, 2, 4 of 6
        taken = set()
        first, reused = choose(found, 0.9, 6, taken)
        self.assertEqual((first.start, reused, first.options), (4, False, 3))
        second, reused = choose(found, 0.9, 6, taken)
        self.assertEqual((second.start, reused), (2, False))

    def test_choose_reports_reuse_when_nothing_is_free(self):
        found = self.find(["good"], "good food")
        taken = set()
        choose(found, 0.0, 2, taken)
        self.assertTrue(choose(found, 0.0, 2, taken)[1])


class FlipTests(unittest.TestCase):
    def test_primary_drops_sentences_the_classifier_misreads(self):
        self.assertIsNone(flipped("neutral", "positive", "neutral"))
        self.assertTrue(flipped("neutral", "neutral", "positive"))
        self.assertFalse(flipped("neutral", "neutral", "neutral"))

    def test_robustness_compares_with_the_reference_label(self):
        self.assertFalse(flipped("neutral", "positive", "positive", ROBUSTNESS))
        self.assertTrue(flipped("neutral", "positive", "neutral", ROBUSTNESS))

    def test_definitions_agree_where_the_reference_is_right(self):
        for translation in ("negative", "neutral", "positive"):
            self.assertEqual(
                flipped("negative", "negative", translation, PRIMARY),
                flipped("negative", "negative", translation, ROBUSTNESS),
            )

    def test_rejects_unknown_definition(self):
        with self.assertRaises(ValueError):
            flipped("neutral", "neutral", "neutral", "against-gold")


class AnalysisTests(unittest.TestCase):
    def test_repairs_counts(self):
        from rq3.analyze import repairs

        def sentence(i, original, ind, eng):
            return [{"language": "ngaju", "id": str(i), "condition": c, "flip_x": f}
                    for c, f in zip(("original", "indonesian", "english"), (original, ind, eng))]

        rows = (sentence(1, 1, 0, 1) + sentence(2, 1, 0, 0) + sentence(3, 1, 1, 0)
                + sentence(4, 0, 1, 0) + sentence(5, "", "", ""))
        r = repairs(rows, "x")
        self.assertEqual(r["sentences"], 4)   # sentence 5 is not counted
        self.assertEqual(r["original flips"], 3)
        self.assertEqual((r["repaired indonesian"], r["repaired english"]), (2, 2))
        self.assertEqual((r["only indonesian repairs"], r["only english repairs"]), (1, 1))
        self.assertEqual((r["broken indonesian"], r.get("broken english", 0)), (1, 0))

    def test_statistics(self):
        from rq3.analyze import statistics

        def sentence(i, carried, original, ind, eng):
            return [{"language": "ngaju", "id": str(i), "condition": c, "carried": carried, "flip_x": f}
                    for c, f in zip(("original", "indonesian", "english"), (original, ind, eng))]

        rows = (sentence(1, 0, 1, 0, 1) + sentence(2, 0, 1, 0, 0) + sentence(3, 1, 1, 1, 0)
                + sentence(4, 1, 0, 1, 0) + sentence(5, 1, "", "", ""))
        found = {(r["comparison"], r["group"]): r for r in statistics(rows, "x")}
        repair = found["repair rate: indonesian - english", "all"]
        self.assertEqual(repair["counts"], "2 vs 2 of 3 flips")
        self.assertEqual(repair["value"], 0.0)   # one sentence repaired by each alone
        self.assertEqual(found["flip rate: indonesian - original", "all"]["counts"],
                         "2 repaired, 1 broken, of 4")
        lost = found["flip rate: lost - carried", "ngaju"]
        self.assertEqual(lost["counts"], "2/2 vs 1/2")
        self.assertAlmostEqual(lost["value"], 0.5)

    def test_translation_quality(self):
        if importlib.util.find_spec("sacrebleu") is None:
            self.skipTest("needs sacrebleu")
        from rq3.analyze import translation_quality

        rows = [{"language": "ngaju", "id": "1", "condition": "original", "translation": "The food was good."},
                {"language": "ngaju", "id": "1", "condition": "english", "translation": "ignored"}]
        result = translation_quality(rows, {"1": "The food was good."})
        self.assertEqual([(r["group"], round(r["value"])) for r in result], [("ngaju", 100), ("all", 100)])


class FigureTests(unittest.TestCase):
    def test_axis_makes_room_for_the_widest_interval(self):
        from rq3.figure import x_limit

        self.assertEqual(x_limit({("a", "b"): (1, 10)}), 50)
        self.assertEqual(x_limit({("a", "b"): (9, 10)}), 100)   # Wilson upper end about 98%
        self.assertEqual(x_limit({("a", "b"): (45, 100)}), 60)

    def test_combined_figure_names_known_models(self):
        from neighbor.translation import MODELS
        from rq3.figure import MODEL_NAMES

        self.assertLessEqual(set(MODEL_NAMES), set(MODELS))
        self.assertEqual(next(iter(MODEL_NAMES)), "gemma-4-e4b")   # the main model on the left

    def test_load_reads_every_bar(self):
        from rq3.figure import CONDITIONS, POOLED, load

        counts = load()
        for language in (*LANGUAGES, POOLED):
            for condition in CONDITIONS:
                flips, n = counts[language, condition]
                self.assertLessEqual(flips, n)
        self.assertEqual(counts[POOLED, "original"], (106, 685))


class ReviewTests(unittest.TestCase):
    def test_dropped_sentences(self):
        from rq3.review import dropped, sentiment_drops, substitution_drops

        self.assertEqual(len(substitution_drops()), 11)
        self.assertEqual(len(sentiment_drops()), 96)
        result = dropped()
        self.assertEqual(len(result), 107)
        self.assertIn(("ngaju", "58"), result)   # "kinda" for words meaning "good"
        self.assertIn(("ngaju", "64"), result)   # "horror" for "afraid"
        self.assertIn(("balinese", "122"), result)   # only "Thank you." closing a notice
        self.assertNotIn(("ngaju", "284"), result)   # "horrible": keep, check
        self.assertNotIn(("ngaju", "308"), result)   # "well" from "as well": keep, check

    def test_sentiment_review_names_clean_words(self):
        if not HAS_VADER:
            self.skipTest("needs vaderSentiment")
        from collections import defaultdict

        from rq3.review import SENTIMENT_REVIEW, not_sentiment, word_key
        from rq3.sample import clean_matches

        rows = load_sentences()
        words = defaultdict(list)
        for language in LANGUAGES:
            for m in clean_matches(language, rows):
                words[language, str(m.sentence.id)].append(word_key(m))
        listed = not_sentiment()
        self.assertLessEqual(listed, {k for ks in words.values() for k in ks})
        with open(SENTIMENT_REVIEW, newline="") as f:
            decision = {(r["language"], r["id"]): r["sentence"] for r in csv.DictReader(f)}
        for sentence, d in decision.items():
            # Dropped exactly when none of the sentence's clean words carries sentiment.
            all_listed = all(k in listed for k in words[sentence])
            self.assertEqual(d, "drop" if all_listed else "keep", sentence)

    def test_review_covers_every_flagged_sentence(self):
        if not HAS_VADER:
            self.skipTest("needs vaderSentiment")
        from rq3.review import REVIEW
        from rq3.sample import clean_matches

        with open(REVIEW, newline="") as f:
            reviewed = {(r["language"], int(r["id"])) for r in csv.DictReader(f)}
        rows = load_sentences()
        flagged = {(language, m.sentence.id) for language in LANGUAGES
                   for m in clean_matches(language, rows) if m.flags}
        self.assertLessEqual(flagged, reviewed)


class LocalOnlyTests(unittest.TestCase):
    def test_share_leaves_out_numbers(self):
        from rq3.local_only import local_only_share

        # "nasi" is shared; "jaen", "gati" and "ento" have no close Indonesian word.
        self.assertEqual(local_only_share("Jaen gati nasi ento", "Nasi itu enak sekali"), 0.75)
        self.assertAlmostEqual(local_only_share("Jaen gati nasi 2", "Nasi itu enak sekali"), 2 / 3)

    def test_weighted_difference_across_strata(self):
        from rq3.local_only import stratified_permutation

        # Differences +1 (weight 1*1/2) and -2 (weight 1*3/4): (0.5 - 1.5) / 1.25.
        difference, _ = stratified_permutation([([0, 1], [0, 1]), ([0, 2, 2, 2], [1, 0, 0, 0])], 10)
        self.assertAlmostEqual(difference, -0.8)

    def test_permutation_p(self):
        from rq3.local_only import stratified_permutation

        # 3 flips among 6: only 2 of the 20 ways to place them are this extreme.
        difference, p = stratified_permutation([([0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1])], 5000)
        self.assertEqual(difference, 1.0)
        self.assertAlmostEqual(p, 0.1, delta=0.02)
        self.assertEqual(stratified_permutation([([0.5] * 4, [1, 0, 1, 0])], 100), (0.0, 1.0))

    def test_compare_holds_the_gold_label_fixed(self):
        from rq3.local_only import compare

        # Flipped sentences are all neutral, and neutral ones have more local-only
        # words, but within each label flips are unrelated to the share.
        rows = [{"language": "ngaju", "label": label, "share": share,
                 "flip_reference-conditioned": flip, "flip_reference-label": flip}
                for label, share, flip in [("neutral", 0.9, "1"), ("neutral", 0.9, "0"),
                                           ("positive", 0.1, "0"), ("positive", 0.1, "0")]]
        r = compare(rows, {"all": lambda row: True}, 100)
        ngaju = next(x for x in r if x["language"] == "ngaju" and x["definition"] == "reference-conditioned")
        self.assertEqual(ngaju["share flipped"], 0.9)
        self.assertLess(ngaju["share not flipped"], 0.9)
        self.assertEqual((ngaju["difference"], ngaju["p"]), (0.0, 1.0))

    def test_strata_without_contrast_are_skipped(self):
        from rq3.local_only import stratified_permutation

        self.assertEqual(stratified_permutation([([0.1, 0.2], [0, 0]), ([0.3], [1])]), (None, None))


@unittest.skipUnless(HAS_VADER, "needs vaderSentiment")
class CleanSampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rq3.sample import clean_matches

        cls.rows = load_sentences()
        cls.clean = {language: clean_matches(language, cls.rows) for language in LOCAL_LANGUAGES}

    def test_reproduces_the_notebook_counts(self):
        with open(ROOT / "results/eda/rq3_clean_sample.csv", newline="") as f:
            expected = {row[""]: row for row in csv.DictReader(f)}
        for language, matches in self.clean.items():
            ids = {m.sentence.id for m in matches}
            neutral = {m.sentence.id for m in matches if m.sentence.label == "neutral"}
            with self.subTest(language=language):
                self.assertEqual(len(ids), int(expected[language]["aligned n, all splits"]))
                self.assertEqual(len(neutral), int(expected[language]["aligned neutral, all splits"]))

    def test_known_substitutes(self):
        found = {(m.language, m.sentence.id, m.match.form): m for m in self.clean["balinese"] + self.clean["buginese"]}
        jejeh = found["balinese", 799, "jejeh"]
        self.assertEqual((jejeh.indonesian.text, jejeh.english.text, jejeh.english.how), ("takut", "feared", "affixed"))
        sebet = found["balinese", 975, "sebet"]
        self.assertEqual((sebet.indonesian.text, sebet.english.text, sebet.flags), ("sedih", "sad", ()))

    def test_flags_an_english_substitute_far_from_its_indonesian_one(self):
        meja = next(m for m in self.clean["buginese"] if m.sentence.id == 284 and m.match.form == "meja")
        self.assertEqual(meja.english.text, "horrible")
        self.assertTrue(any("of a sentence from" in flag for flag in meja.flags))

    def test_repeated_word_takes_successive_places(self):
        ancak = [m for m in self.clean["minangkabau"] if m.sentence.id == 597 and m.match.form == "ancak"]
        self.assertEqual([m.indonesian.text for m in ancak], ["bagus", "indah", "cantik"])

    def test_few_shot_draw(self):
        clean_ids = {m.sentence.id for language in LANGUAGES for m in self.clean[language]}
        shots = draw_few_shot(clean_ids)
        self.assertEqual(shots, draw_few_shot(clean_ids))
        self.assertEqual(sorted(r.label for r in shots), sorted(l for l, k in FEW_SHOT_LABELS.items() for _ in range(k)))
        low, high = FEW_SHOT_WORDS
        for r in shots:
            self.assertEqual(r.split, "train")
            self.assertNotIn(r.id, clean_ids)
            self.assertTrue(low <= len(r.text["english"].split()) <= high)
            self.assertEqual(len(r.text), 12)


class TokenizeSpansTests(unittest.TestCase):
    def test_matches_tokenize_on_the_whole_corpus(self):
        from neighbor.lexicon import tokenize

        for row in load_sentences():
            for language, text in row.text.items():
                spans = tokenize_spans(text)
                self.assertEqual([w for w, _, _ in spans], tokenize(text), (row.id, language))

    def test_offsets_point_into_the_original_text(self):
        text = "Café’s  BAIK-baik!"
        self.assertEqual([text[s:e] for _, s, e in tokenize_spans(text)], ["Café’s", "BAIK-baik"])


if __name__ == "__main__":
    unittest.main()
