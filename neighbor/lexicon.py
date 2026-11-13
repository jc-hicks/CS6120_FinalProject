"""Find lexicon words in corpus sentences and label them against Indonesian.

    from neighbor.data import load_lexicon, load_sentences
    from neighbor.lexicon import LexiconIndex, group, tokenize

    index = LexiconIndex(load_lexicon("javanese"))
    row = load_sentences("test", ("javanese", "indonesian"))[0]
    for match in index.find(tokenize(row.text["javanese"])):
        match.form, match.headwords, group(match.tokens, tokenize(row.text["indonesian"]))

A word is "shared" if it appears in the Indonesian parallel sentence, a
"near-cognate" if it is close in spelling to a word there, and "local-only"
otherwise (the proposal's definition). This is a minimal version for RQ3's
exploratory counts (eda_rq3.ipynb). RQ2's sentence labeler, which also removes
names and numbers and uses a stricter near-cognate rule, is in neighbor.words.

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

# Words may contain inner hyphens (reduplication, "baik-baik") and apostrophes
# (Buginese "de'", Acehnese "meu'ah"), and may end in an apostrophe (Buginese
# "ladde'", Madurese "engko'"), which marks a glottal stop.
_WORD = re.compile(r"[a-z0-9]+(?:['\-][a-z0-9]+)*'?")

SHARED = "shared"
NEAR_COGNATE = "near-cognate"
LOCAL_ONLY = "local-only"
DEFAULT_THRESHOLD = 0.7


def tokenize(text: str) -> list[str]:
    """Lowercase, fold diacritics and split into words, dropping punctuation."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(char for char in decomposed if not unicodedata.combining(char))
    return _WORD.findall(folded.replace("’", "'"))


def similarity(a: str, b: str) -> float:
    """1 minus the Levenshtein distance divided by the longer length."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return 1 - previous[-1] / max(len(a), len(b))


def group(
    form: Sequence[str],
    indonesian: Iterable[str],
    threshold: float = DEFAULT_THRESHOLD,
) -> str:
    """Label a word, or a multi-word form, against its Indonesian parallel.

    A multi-word form is shared only if all its words are, and local-only if
    any of its words has no shared or near-cognate counterpart.
    """
    pool = set(indonesian)
    if all(word in pool for word in form):
        return SHARED
    if all(
        word in pool or any(similarity(word, other) >= threshold for other in pool)
        for word in form
    ):
        return NEAR_COGNATE
    return LOCAL_ONLY


def is_local_only(
    match: "Match",
    indonesian: Iterable[str],
    threshold: float = DEFAULT_THRESHOLD,
) -> bool:
    """Whether a lexicon match is local-only, for RQ3.

    Stricter than ``group``: the form must also differ from its own Indonesian
    headwords. Otherwise Javanese "aku" counts as local-only whenever the
    Indonesian parallel happens to say "saya", although "aku" is Indonesian.
    """
    if group(match.tokens, indonesian, threshold) != LOCAL_ONLY:
        return False
    return all(
        group(match.tokens, headword.split(), threshold) == LOCAL_ONLY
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
