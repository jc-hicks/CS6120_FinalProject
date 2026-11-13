"""Label the words of a local-language sentence by their overlap with Indonesian.

This is the word grouping for RQ2. Each word of a local sentence gets one label,
decided against its Indonesian parallel sentence:

    shared        spelled exactly like a word in the Indonesian sentence
    near_cognate  close in spelling to a word there (see ``is_near_cognate``)
    local_only    neither of the above
    name          a proper name, left out of the masking groups
    number        contains a digit, left out of the masking groups

    from neighbor.data import load_sentences
    from neighbor.words import label_sentence

    row = load_sentences("test")[0]
    words = label_sentence(row.text["javanese"], row.text["indonesian"],
                           row.text.get("english"))
    [(w.text, w.label) for w in words]

Each ``Word`` keeps its character offsets so the masking experiment can replace
it in the original sentence. Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SHARED = "shared"
NEAR_COGNATE = "near_cognate"
LOCAL_ONLY = "local_only"
NAME = "name"
NUMBER = "number"

# The three groups RQ2 masks, in order of overlap with Indonesian.
GROUPS = (SHARED, NEAR_COGNATE, LOCAL_ONLY)
LABELS = GROUPS + (NAME, NUMBER)

# Near-cognate thresholds, chosen on the test split by reading the closest
# matches at each similarity level and checking them against the lexicon (see
# cognate_agreement in eda/analysis.py). Below 0.67, most matches are unrelated
# words.
MIN_SIMILARITY = 0.67
MIN_LENGTH = 3
# Short words reach 0.67 or more with a single edit, often an unrelated word
# that differs in its first letter (Balinese "kada" and "rada", Javanese "kaya"
# and "saya"). For them the first two letters must match.
SHORT_LENGTH = 4
SHORT_PREFIX = 2

# A word is letters and digits, joined by inner hyphens ("anre-anre") and with
# apostrophes, which mark a glottal stop in several languages ("pera'").
_TOKEN = re.compile(r"[A-Za-z0-9']+(?:-[A-Za-z0-9']+)*")
_SENTENCE_END = re.compile(r"[.!?]\s*$")


@dataclass(frozen=True)
class Word:
    """One word of a local sentence and its label.

    ``start`` and ``end`` are character offsets into the sentence, and
    ``index`` is the word's position among the sentence's words. ``match`` is
    the closest Indonesian word and ``similarity`` its similarity, from 0 to 1.
    """

    text: str
    start: int
    end: int
    index: int
    label: str
    match: str | None
    similarity: float


def tokenize(sentence: str) -> list[tuple[str, int, int]]:
    """Return (word, start, end) for each word, skipping lone apostrophes."""
    return [
        (m.group(), m.start(), m.end())
        for m in _TOKEN.finditer(sentence)
        if _key(m.group())
    ]


def similarity(a: str, b: str) -> float:
    """One minus the edit distance, divided by the length of the longer word."""
    if not a and not b:
        return 1.0
    return 1 - _edit_distance(a, b) / max(len(a), len(b))


def is_near_cognate(word: str, indonesian: str) -> bool:
    """Whether two different lowercase words are close enough to count as cognates."""
    shorter = min(len(word), len(indonesian))
    if shorter < MIN_LENGTH or similarity(word, indonesian) < MIN_SIMILARITY:
        return False
    if shorter <= SHORT_LENGTH and word[:SHORT_PREFIX] != indonesian[:SHORT_PREFIX]:
        return False
    return True


def label_sentence(
    local: str, indonesian: str, english: str | None = None
) -> list[Word]:
    """Label every word of ``local`` against its Indonesian parallel.

    ``english`` is the English reference. It is used only to find names, and
    can be None when that cell is missing.
    """
    indonesian_words = {_key(w) for w, _, _ in tokenize(indonesian)}
    names = _names(indonesian, english)

    words = []
    for index, (text, start, end) in enumerate(tokenize(local)):
        key = _key(text)
        match, score = _closest(key, indonesian_words)
        if any(char.isdigit() for char in key):
            label = NUMBER
        elif key in names:
            label = NAME
        elif key in indonesian_words:
            label = SHARED
        elif match is not None and is_near_cognate(key, match):
            label = NEAR_COGNATE
        else:
            label = LOCAL_ONLY
        words.append(Word(text, start, end, index, label, match, score))
    return words


def _key(word: str) -> str:
    """The form used for comparison: lowercase, without outer apostrophes."""
    return word.lower().strip("'")


def _closest(word: str, candidates: set[str]) -> tuple[str | None, float]:
    if word in candidates:
        return word, 1.0
    best, best_score = None, 0.0
    for candidate in sorted(candidates):  # Sorted so ties break the same way.
        score = similarity(word, candidate)
        if score > best_score:
            best, best_score = candidate, score
    return best, best_score


def _names(indonesian: str, english: str | None) -> set[str]:
    """Words that look like proper names in this row.

    A name is capitalized in the middle of a sentence and also appears in the
    Indonesian sentence. The capital is taken from the English reference when
    there is one, since English capitalizes names reliably, and otherwise from
    the Indonesian sentence. Requiring the word in Indonesian keeps ordinary
    local words that happen to match a capitalized English word, like Buginese
    "i", from being taken as names.
    """
    indonesian_words = {_key(w) for w, _, _ in tokenize(indonesian)}
    capitalized = _mid_sentence_capitals(english or indonesian)
    return capitalized & indonesian_words


def _mid_sentence_capitals(sentence: str) -> set[str]:
    found = set()
    for word, start, _ in tokenize(sentence):
        if start == 0 or _SENTENCE_END.search(sentence[:start]):
            continue
        if word[0].isupper():
            found.add(_key(word))
    return found


def _edit_distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b))
            )
        previous = current
    return previous[-1]
