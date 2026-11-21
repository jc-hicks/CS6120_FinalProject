"""Find lexicon words in corpus sentences and label them against Indonesian.

    from neighbor.data import load_lexicon, load_sentences
    from neighbor.lexicon import LexiconIndex, group, tokenize

    index = LexiconIndex(load_lexicon("javanese"))
    row = load_sentences("test", ("javanese", "indonesian"))[0]
    for match in index.find(tokenize(row.text["javanese"])):
        match.form, match.headwords, group(match.tokens, tokenize(row.text["indonesian"]))

A word is "shared" if it appears in the Indonesian parallel sentence, a
"near-cognate" if its closest word there passes RQ2's near-cognate rule
(``neighbor.words.is_near_cognate``), and "local-only" otherwise. RQ3 reuses
that rule so both questions split words the same way. This module only adds
lexicon matching, which RQ3 needs to find substitutable words; RQ2's sentence
labeler, which also removes names and numbers, is in neighbor.words.

Matching is exact on whole tokens, so an affixed form such as Javanese
"nyenengake" does not match the lexicon form "seneng". That undercounts, but it
is the right unit for RQ3, which substitutes whole tokens.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

from neighbor.data import LexiconEntry
from neighbor.words import is_near_cognate, similarity

# Words may contain inner hyphens (reduplication, "baik-baik") and apostrophes
# (Buginese "de'", Acehnese "meu'ah"), and may end in an apostrophe (Buginese
# "ladde'", Madurese "engko'"), which marks a glottal stop.
_WORD = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*'?")

SHARED = "shared"
NEAR_COGNATE = "near-cognate"
LOCAL_ONLY = "local-only"


def tokenize(text: str) -> list[str]:
    """Lowercase, fold diacritics and split into words, dropping punctuation."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(char for char in decomposed if not unicodedata.combining(char))
    return _WORD.findall(folded.replace("’", "'"))


def tokenize_spans(text: str) -> list[tuple[str, int, int]]:
    """``tokenize``, with each word's start and end offsets in ``text``.

    Folding is done one character at a time so offsets point into the original
    text, which lets RQ3 replace a matched form in place.
    """
    folded, origin = [], []
    for i, char in enumerate(text):
        for c in unicodedata.normalize("NFKD", char.lower()):
            if not unicodedata.combining(c):
                folded.append("'" if c == "’" else c)
                origin.append(i)
    return [
        (m.group(), origin[m.start()], origin[m.end() - 1] + 1)
        for m in _WORD.finditer("".join(folded))
    ]


def group(form: Sequence[str], indonesian: Iterable[str]) -> str:
    """Label a word, or a multi-word form, against its Indonesian parallel.

    A multi-word form is shared only if all its words are, and local-only if
    any of its words has no shared or near-cognate counterpart. Words are
    compared without outer apostrophes, as in RQ2's labeler.
    """
    pool = {_key(word) for word in indonesian}
    keys = [_key(word) for word in form]
    if all(key in pool for key in keys):
        return SHARED
    if all(key in pool or _has_near_cognate(key, pool) for key in keys):
        return NEAR_COGNATE
    return LOCAL_ONLY


def _key(word: str) -> str:
    return word.strip("'")


def _has_near_cognate(word: str, pool: set[str]) -> bool:
    """RQ2's rule: the closest Indonesian word must pass ``is_near_cognate``.

    The closest word is chosen as in ``neighbor.words.label_sentence``: highest
    similarity, ties broken by the alphabetically first candidate.
    """
    best, best_score = None, 0.0
    for candidate in sorted(pool):
        score = similarity(word, candidate)
        if score > best_score:
            best, best_score = candidate, score
    return best is not None and is_near_cognate(word, best)


def is_local_only(match: "Match", indonesian: Iterable[str]) -> bool:
    """Whether a lexicon match is local-only, for RQ3.

    Stricter than ``group``: the form must also differ from its own Indonesian
    headwords. Otherwise Javanese "aku" counts as local-only whenever the
    Indonesian parallel happens to say "saya", although "aku" is Indonesian.
    """
    if group(match.tokens, indonesian) != LOCAL_ONLY:
        return False
    return all(
        group(match.tokens, headword.split()) == LOCAL_ONLY
        for headword in match.headwords
    )


@dataclass(frozen=True)
class Match:
    """A lexicon form found at ``tokens[start:end]`` of a sentence."""

    start: int
    end: int
    tokens: tuple[str, ...]
    entries: tuple[LexiconEntry, ...]

    @property
    def form(self) -> str:
        return " ".join(self.tokens)

    @property
    def headwords(self) -> tuple[str, ...]:
        """Indonesian equivalents. Several when the form is ambiguous."""
        return tuple(dict.fromkeys(entry.indonesian for entry in self.entries))

    @property
    def english(self) -> tuple[str, ...]:
        """English equivalents, reached through the Indonesian headwords."""
        return tuple(
            dict.fromkeys(word for entry in self.entries for word in entry.english)
        )


class LexiconIndex:
    """Finds the forms of one language's lexicon in tokenized sentences."""

    def __init__(self, entries: Iterable[LexiconEntry]):
        self._entries: dict[tuple[str, ...], list[LexiconEntry]] = {}
        for entry in entries:
            key = tuple(tokenize(entry.local))
            if key:
                self._entries.setdefault(key, []).append(entry)
        self._longest = max((len(key) for key in self._entries), default=0)

    def __len__(self) -> int:
        return len(self._entries)

    def find(self, tokens: Sequence[str]) -> list[Match]:
        """Non-overlapping matches, left to right, preferring longer forms."""
        matches = []
        i = 0
        while i < len(tokens):
            for size in range(min(self._longest, len(tokens) - i), 0, -1):
                key = tuple(tokens[i : i + size])
                if key in self._entries:
                    matches.append(
                        Match(i, i + size, key, tuple(self._entries[key]))
                    )
                    i += size
                    break
            else:
                i += 1
        return matches


def contains(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    """Whether ``phrase`` occurs as a contiguous run of ``tokens``."""
    size = len(phrase)
    return size > 0 and any(
        tuple(tokens[i : i + size]) == tuple(phrase)
        for i in range(len(tokens) - size + 1)
    )
