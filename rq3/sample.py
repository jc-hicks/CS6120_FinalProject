"""RQ3's clean sample: local-only sentiment words with a substitute in both parallels.

    from rq3.sample import clean_matches
    for m in clean_matches("balinese"):
        m.sentence.id, m.match.form, m.indonesian.text, m.english.text, m.flags

Moved from eda_rq3.ipynb, which explains the polarity rule and the exclusion
list. Its counts are reproduced exactly; tests/test_rq3.py checks them against
results/eda/rq3_clean_sample.csv. A lexicon match is clean when it is

- a sentiment word: its Indonesian headwords are polar, by the mean VADER
  valence of their English translations, unless excluded by hand;
- local-only against the Indonesian parallel (neighbor.lexicon.is_local_only);
- aligned: a headword appears in the Indonesian sentence and a translation in
  the English reference, exactly or affixed (kecewa in mengecewakan,
  disappoint in disappointing).

Each clean match carries both substitutes in the form found there (takut,
feared), so the Indonesian and English conditions get the same sense. The
parallels are not word-aligned, so when a headword or translation appears in
several places, each clean word takes the place nearest its relative position
that no earlier clean word took: the Indonesian substitute nearest the local
word, then the English one nearest the Indonesian substitute, since Indonesian
and English share word order more reliably than the local languages do.
Translations mostly keep word order, so a word repeated through a review
(Buginese *makanja'*, "good") gets each of the reference's good words in turn
rather than the same one every time. A substitute can still belong to another
source word; ``flags`` marks the cases this module can detect.

Needs ``pip install vaderSentiment`` for the polarity rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

from neighbor.data import LOCAL_LANGUAGES, Sentence, load_lexicon, load_sentences
from neighbor.lexicon import LexiconIndex, Match, is_local_only, tokenize, tokenize_spans

NEGATOR, INTENSIFIER = "negator", "intensifier"
POSITIVE, NEGATIVE, MIXED, OTHER = "positive", "negative", "mixed", "other"
POLAR = frozenset({POSITIVE, NEGATIVE, MIXED})
POLAR_THRESHOLD = 0.5   # |mean VADER valence| of a headword's English translations

NEGATORS = frozenset({"tidak"})
INTENSIFIERS = frozenset({"sangat", "amat", "teramat", "super"})
# Polar only through an unrelated English sense; not evaluative in this corpus.
NOT_SENTIMENT = frozenset({
    "bagi", "beberapa", "berarti", "besar", "daya", "ha", "harga", "hati", "ikut", "jenis",
    "karya", "keluar", "kesan", "mundur", "nilai", "padat", "panas", "pasti", "raya", "saham",
    "seperti", "serikat", "silahkan", "tentu", "tertentu", "tutup", "ya",
    "api", "asing", "capai", "kena", "lawan", "lewat", "menahan", "mengamankan",
    "mengeluarkan", "menurunkan", "potong", "pukul", "sendiri",
    # Found by reading the most frequent local-only matches: modals, "true",
    # "time"/"opportunity", "one"/"whole", "person"/"perpetrator", "get", "receive".
    "anti", "benar", "ingin", "mampu", "kesempatan", "utuh", "cepat", "pelaku",
    "mendapatkan", "menerima", "lupa", "rela",
})

# A single-word phrase of at least this many letters also matches affixed words.
MIN_AFFIX_LENGTH = 4
# Flag substitutes whose relative positions in the Indonesian and English
# sentences differ by more than this. The median gap is 0.04; about 5% exceed it.
MAX_POSITION_GAP = 0.4


def _indonesian_affix(word: str, phrase: str) -> bool:
    return phrase in word


def _english_affix(word: str, phrase: str) -> bool:
    return word.startswith(phrase)


@dataclass(frozen=True)
class Substitute:
    """A headword or translation as found in a parallel sentence."""

    text: str         # as written there, lowercased: "mengecewakan", "feared"
    phrase: str       # the lexicon headword or translation that matched it
    how: str          # "exact" or "affixed"
    start: int        # token positions in the parallel sentence
    end: int
    options: int = 1  # places it could have been taken from; above 1, a choice was made


@dataclass(frozen=True)
class CleanMatch:
    language: str
    sentence: Sentence
    match: Match          # token positions in the local sentence
    category: str         # positive, negative or mixed
    indonesian: Substitute
    english: Substitute
    flags: tuple[str, ...]


@lru_cache(maxsize=1)
def vader_lexicon() -> dict[str, float]:
    import vaderSentiment

    path = Path(vaderSentiment.__file__).parent / "vader_lexicon.txt"
    vader = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, valence, *_ = line.split("\t")
            vader[word] = float(valence)
    return vader


@lru_cache(maxsize=1)
def english_of() -> dict[str, tuple[str, ...]]:
    """English translations of every Indonesian headword, over all lexicons.

    As in the notebook, a headword listed in several lexicons keeps the last
    language's translations.
    """
    result = {}
    for language in LOCAL_LANGUAGES:
        for entry in load_lexicon(language):
            result[entry.indonesian] = entry.english
    return result


@lru_cache(maxsize=1)
def headwords_of() -> dict[str, frozenset[str]]:
    """The reverse of ``english_of``: the headwords each translation belongs to."""
    result: dict[str, set[str]] = {}
    for headword, translations in english_of().items():
        for translation in translations:
            result.setdefault(translation, set()).add(headword)
    return {translation: frozenset(h) for translation, h in result.items()}


def headword_category(headword: str) -> str:
    if headword in NEGATORS:
        return NEGATOR
    if headword in INTENSIFIERS:
        return INTENSIFIER
    vader = vader_lexicon()
    scores = [vader[w] for w in english_of()[headword] if w in vader]
    mean = sum(scores) / len(scores) if scores else 0.0
    if headword in NOT_SENTIMENT or abs(mean) < POLAR_THRESHOLD:
        return OTHER
    return POSITIVE if mean > 0 else NEGATIVE


@lru_cache(maxsize=1)
def headword_categories() -> dict[str, str]:
    return {headword: headword_category(headword) for headword in english_of()}


def match_category(headwords: Iterable[str]) -> str:
    """A form's category from its headwords; negators and intensifiers win."""
    categories = headword_categories()
    found = {categories[h] for h in headwords}
    for category in (NEGATOR, INTENSIFIER):
        if category in found:
            return category
    polar = found & {POSITIVE, NEGATIVE}
    if len(polar) == 1:
        return polar.pop()
    return MIXED if polar else OTHER


def find_candidates(
    phrases: Iterable[str],
    text: str,
    spans: Sequence[tuple[str, int, int]],
    affix: Callable[[str, str], bool],
) -> list[Substitute]:
    """Every place a phrase appears in a parallel sentence, exactly or else affixed.

    Affixed places are returned only when no phrase appears exactly, as in the
    notebook's alignment check.
    """
    tokens = [word for word, _, _ in spans]
    exact, affixed = [], []
    for phrase in phrases:
        key = tokenize(phrase)
        size = len(key)
        if not size:
            continue
        for i in range(len(tokens) - size + 1):
            if tokens[i:i + size] == key:
                exact.append((phrase, "exact", i, i + size))
        if size == 1 and len(key[0]) >= MIN_AFFIX_LENGTH:
            for i, word in enumerate(tokens):
                if word != key[0] and affix(word, key[0]):
                    affixed.append((phrase, "affixed", i, i + 1))
    return [
        Substitute(text[spans[start][1]:spans[end - 1][2]].lower(), phrase, how, start, end)
        for phrase, how, start, end in (exact or affixed)
    ]


def choose(
    candidates: Sequence[Substitute], position: float, length: int, taken: set[int]
) -> tuple[Substitute, bool]:
    """The candidate for a clean word at ``position`` (0 to 1) in its sentence.

    Prefers places no earlier clean word took, then the one nearest the same
    relative position in the parallel sentence (``length`` tokens long), then
    the longer phrase. Returns the choice and whether it reuses a taken place.
    """
    free = [c for c in candidates if not taken & set(range(c.start, c.end))]
    pool = free or list(candidates)
    best = min(pool, key=lambda c: (
        abs((c.start + c.end) / 2 / length - position), -len(c.phrase), c.start,
    ))
    taken.update(range(best.start, best.end))
    return Substitute(best.text, best.phrase, best.how, best.start, best.end, len(candidates)), not free


def clean_matches(language: str, rows: Sequence[Sentence] | None = None) -> list[CleanMatch]:
    """Every clean match in a local language, all splits, in sentence order."""
    rows = load_sentences() if rows is None else rows
    index = LexiconIndex(load_lexicon(language))
    result = []
    for row in rows:
        if language not in row.text or "english" not in row.text:
            continue
        local = tokenize(row.text[language])
        indonesian = tokenize_spans(row.text["indonesian"])
        english = tokenize_spans(row.text["english"])
        taken_ind, taken_eng = set(), set()
        for match in index.find(local):
            category = match_category(match.headwords)
            if category not in POLAR or not is_local_only(match, [w for w, _, _ in indonesian]):
                continue
            ind = find_candidates(match.headwords, row.text["indonesian"], indonesian, _indonesian_affix)
            eng = find_candidates(match.english, row.text["english"], english, _english_affix)
            if not (ind and eng):
                continue
            ind, ind_reused = choose(ind, _position(match, len(local)), len(indonesian), taken_ind)
            eng, eng_reused = choose(eng, _position(ind, len(indonesian)), len(english), taken_eng)
            gap = abs(_position(eng, len(english)) - _position(ind, len(indonesian)))
            flags = _flags(match, ind, eng, ind_reused, eng_reused, gap, row.text["indonesian"], indonesian)
            result.append(CleanMatch(language, row, match, category, ind, eng, flags))
    return result


def _position(span, length: int) -> float:
    """Relative position, 0 to 1, of the middle of a token span."""
    return (span.start + span.end) / 2 / length


def _flags(match, ind, eng, ind_reused, eng_reused, gap, indonesian_text, indonesian_spans) -> tuple[str, ...]:
    """Reasons a substitute may belong to another word of the sentence.

    - It was already taken by an earlier clean word, because the sentence has
      fewer places for it than clean words that need it.
    - The English substitute sits far from the Indonesian one (Buginese *meja*
      "bad" gets "horrible", which translates *parah* at the other end of the
      sentence; the reference renders *jelek* as "low").
    - The English substitute also translates another headword that appears
      elsewhere in the Indonesian sentence, so it may be that word's
      translation ("like" can also translate *seperti*, "as").
    """
    flags = []
    for side, sub, reused in (("indonesian", ind, ind_reused), ("english", eng, eng_reused)):
        if reused:
            flags.append(f"{side} '{sub.text}' already taken by another word")
    if gap > MAX_POSITION_GAP:
        flags.append(f"english '{eng.text}' is {gap:.2f} of a sentence from '{ind.text}'")
    for headword in sorted(headwords_of().get(eng.phrase, frozenset()) - set(match.headwords)):
        for other in find_candidates([headword], indonesian_text, indonesian_spans, _indonesian_affix):
            if not set(range(other.start, other.end)) & set(range(ind.start, ind.end)):
                flags.append(f"english '{eng.text}' may translate '{other.text}'")
                break
    return tuple(flags)
