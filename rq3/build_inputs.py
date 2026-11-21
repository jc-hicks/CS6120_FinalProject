"""Build RQ3's inputs: the five few-shot examples and the substituted sentences.

Run from the repo root: python3 -m rq3.build_inputs

Writes:

- results/few_shot.csv: the five training sentences shown in every translation
  prompt, shared with RQ2. Drawn with a fixed seed, 2 negative, 1 neutral and
  2 positive, from training sentences usable in all 12 languages, outside
  RQ3's clean sample (so no clean sentence is lost to the prompt), and 10-35
  English words long.
- results/rq3/variants.csv: one row per clean sentence and language, with the
  original and both substituted versions. Every clean word in a sentence is
  replaced at once, by the word as it appears in the Indonesian sentence or
  the English reference; other words stay as they are in all three.
- results/rq3/substitutions.csv: one row per clean word, with both substitutes,
  how they were found and any alignment flags (see rq3.sample).
"""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Sequence

from neighbor.data import LANGUAGES as ALL_LANGUAGES, Sentence, load_sentences
from neighbor.lexicon import tokenize_spans
from rq3 import LANGUAGES
from rq3.sample import CleanMatch, clean_matches

OUT = Path("results/rq3")
FEW_SHOT_PATH = Path("results/few_shot.csv")
FEW_SHOT_SEED = 6120
FEW_SHOT_LABELS = {"negative": 2, "neutral": 1, "positive": 2}
FEW_SHOT_WORDS = (10, 35)   # English words, inclusive


def draw_few_shot(exclude: set[int], seed: int = FEW_SHOT_SEED) -> list[Sentence]:
    """Five training sentences for the prompt, in prompt order."""
    low, high = FEW_SHOT_WORDS
    pool = sorted(
        (r for r in load_sentences("train", languages=ALL_LANGUAGES)
         if r.id not in exclude and low <= len(r.text["english"].split()) <= high),
        key=lambda r: r.id,
    )
    rng = random.Random(seed)
    shots = []
    for label, k in FEW_SHOT_LABELS.items():
        shots += rng.sample([r for r in pool if r.label == label], k)
    rng.shuffle(shots)
    return shots


def substitute(text: str, replacements: Sequence[tuple[int, int, str]]) -> str:
    """Replace token runs of ``text`` in place.

    ``replacements`` holds (start, end, word) in token positions of
    ``neighbor.lexicon.tokenize``. Punctuation inside a run, such as the hyphen
    of a reduplication, goes with it. A capitalized run gets a capitalized word.
    """
    spans = tokenize_spans(text)
    out, last = [], 0
    for start, end, word in sorted(replacements):
        first, stop = spans[start][1], spans[end - 1][2]
        if text[first].isupper():
            word = word[:1].upper() + word[1:]
        out += [text[last:first], word]
        last = stop
    out.append(text[last:])
    return "".join(out)


def variants(language: str, matches: Sequence[CleanMatch]) -> dict[str, str]:
    """The original sentence and its Indonesian and English substitutions."""
    original = matches[0].sentence.text[language]
    return {
        "original": original,
        "indonesian": substitute(original, [(m.match.start, m.match.end, m.indonesian.text) for m in matches]),
        "english": substitute(original, [(m.match.start, m.match.end, m.english.text) for m in matches]),
    }


def main() -> None:
    rows = load_sentences()
    clean = {language: clean_matches(language, rows) for language in LANGUAGES}
    clean_ids = {m.sentence.id for matches in clean.values() for m in matches}

    shots = draw_few_shot(clean_ids)
    FEW_SHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FEW_SHOT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["order", "id", "label", "english"])
        for order, r in enumerate(shots, 1):
            writer.writerow([order, r.id, r.label, r.text["english"]])

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "substitutions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "language", "id", "split", "label", "form", "category",
            "indonesian", "indonesian_phrase", "indonesian_how", "indonesian_options",
            "english", "english_phrase", "english_how", "english_options", "flags",
        ])
        for language, matches in clean.items():
            for m in matches:
                writer.writerow([
                    language, m.sentence.id, m.sentence.split, m.sentence.label, m.match.form, m.category,
                    m.indonesian.text, m.indonesian.phrase, m.indonesian.how, m.indonesian.options,
                    m.english.text, m.english.phrase, m.english.how, m.english.options, "; ".join(m.flags),
                ])

    print(f"Few-shot ids (seed {FEW_SHOT_SEED}): " + ", ".join(f"{r.id} ({r.label})" for r in shots))
    print(f"\n{'language':12} {'sentences':>9} {'words':>6} {'flagged':>8}")
    with open(OUT / "variants.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["language", "id", "split", "label", "words", "flagged", "original", "indonesian", "english"])
        for language, matches in clean.items():
            by_sentence: dict[int, list[CleanMatch]] = {}
            for m in matches:
                by_sentence.setdefault(m.sentence.id, []).append(m)
            for sentence_matches in by_sentence.values():
                s = sentence_matches[0].sentence
                v = variants(language, sentence_matches)
                flagged = any(m.flags for m in sentence_matches)
                writer.writerow([language, s.id, s.split, s.label, len(sentence_matches), int(flagged),
                                 v["original"], v["indonesian"], v["english"]])
            flagged_n = sum(any(m.flags for m in ms) for ms in by_sentence.values())
            print(f"{language:12} {len(by_sentence):>9} {len(matches):>6} {flagged_n:>8}")
    labels = Counter(m.sentence.label for ms in clean.values() for m in {x.sentence.id: x for x in ms}.values())
    print(f"\nby gold label: {dict(labels)}")


if __name__ == "__main__":
    main()
