"""Sentences dropped after reviewing their substitutions by hand.

results/rq3/substitution_review.csv has one row for each sentence whose
substitutions rq3.sample flagged, plus those found by checking every affixed
match. Each row gives a decision ("keep", "keep, check" or "drop") and the
reason. A sentence is dropped when one of its substitutes is not an equivalent
of its local word there, for example English "kinda" matched as an affixed
form of "kind", or when the clean word carries no sentiment in that sentence.

rq3.analyze and rq3.local_only leave dropped sentences out of everything that
uses the clean sample. The comparison over all sentences (rq3.local_only
--all-sentences) uses only original translations, so it keeps them.
"""

from __future__ import annotations

import csv
from pathlib import Path

REVIEW = Path(__file__).resolve().parent.parent / "results" / "rq3" / "substitution_review.csv"


def dropped(path: Path = REVIEW) -> set[tuple[str, str]]:
    """(language, id) of every sentence dropped after review, ids as strings."""
    with open(path, newline="") as f:
        return {(row["language"], row["id"]) for row in csv.DictReader(f) if row["decision"] == "drop"}
