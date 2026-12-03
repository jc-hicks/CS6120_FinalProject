"""Sentences and words left out after reviewing the clean sample by hand.

Two reviews, each a CSV in results/rq3/:

- substitution_review.csv has one row for each sentence whose substitutions
  rq3.sample flagged, plus those found by checking every affixed match or
  during the sentiment-word review. Each row gives a decision ("keep",
  "keep, check" or "drop") and the reason. A sentence is dropped when one of
  its substitutes is not an equivalent of its local word there, for example
  English "kinda" matched as an affixed form of "kind", or when the clean word
  carries no sentiment in that sentence.
- sentiment_review.csv has one row for each clean word that carries no
  sentiment where it is used, found by reading every headword of the clean
  sample in context: the polarity rule takes a word's polarity from any of its
  Indonesian headwords, so a politeness formula ("terima kasih" closing a
  notice), a verb of belief ("percaya") or a literal sense ("empty seat") can
  get in. A word is identified by its language, sentence id, local form and
  Indonesian and English substitutes. ``sentence`` is "drop" when the
  sentence has no other clean word, and "keep" when it has; a kept sentence's
  listed words are left out of the word-level checks in rq3.analyze.

rq3.analyze and rq3.local_only leave dropped sentences out of everything that
uses the clean sample. The comparison over all sentences (rq3.local_only
--all-sentences) uses only original translations, so it keeps them; it counts
the sentences dropped in the sentiment review as outside the clean sample,
since they have no local-only sentiment word.
"""

from __future__ import annotations

import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results" / "rq3"
REVIEW = RESULTS / "substitution_review.csv"
SENTIMENT_REVIEW = RESULTS / "sentiment_review.csv"

WordKey = tuple[str, str, str, str, str]


def word_key(match) -> WordKey:
    """How sentiment_review.csv names a clean match (rq3.sample.CleanMatch)."""
    return (match.language, str(match.sentence.id), match.match.form,
            match.indonesian.text, match.english.text)


def substitution_drops(path: Path = REVIEW) -> set[tuple[str, str]]:
    """(language, id) of every sentence dropped in the substitution review."""
    with open(path, newline="") as f:
        return {(row["language"], row["id"]) for row in csv.DictReader(f) if row["decision"] == "drop"}


def sentiment_drops(path: Path = SENTIMENT_REVIEW) -> set[tuple[str, str]]:
    """(language, id) of every sentence whose clean words all carry no sentiment."""
    with open(path, newline="") as f:
        return {(row["language"], row["id"]) for row in csv.DictReader(f) if row["sentence"] == "drop"}


def dropped(review: Path = REVIEW, sentiment_review: Path = SENTIMENT_REVIEW) -> set[tuple[str, str]]:
    """(language, id) of every sentence dropped after either review, ids as strings."""
    return substitution_drops(review) | sentiment_drops(sentiment_review)


def not_sentiment(path: Path = SENTIMENT_REVIEW) -> set[WordKey]:
    """word_key of every clean word that carries no sentiment where it is used."""
    with open(path, newline="") as f:
        return {(row["language"], row["id"], row["local"], row["indonesian"], row["english"])
                for row in csv.DictReader(f)}
