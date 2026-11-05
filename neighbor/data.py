"""Load the NusaX parallel corpus and lexicon from ``data/nusax``.

    from neighbor.data import load_sentences, load_lexicon

    pairs = load_sentences("test", languages=("javanese", "english"))
    pairs[0].text["javanese"], pairs[0].text["english"], pairs[0].label

    entries = load_lexicon("javanese")
    entries[0].local, entries[0].indonesian, entries[0].english

Parsing uses the stdlib ``csv`` module on purpose. pandas' default NA handling
can turn real words into missing values: ``nan`` is a Minangkabau word and
``na`` a Toba Batak one. If you read the CSVs with pandas directly, pass
``keep_default_na=False``.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "nusax"

LOCAL_LANGUAGES = (
    "acehnese",
    "balinese",
    "banjarese",
    "buginese",
    "javanese",
    "madurese",
    "minangkabau",
    "ngaju",
    "sundanese",
    "toba_batak",
)
LANGUAGES = LOCAL_LANGUAGES + ("indonesian", "english")
SPLITS = ("train", "valid", "test")

_NOTE = "annotator note written in Indonesian, not a translation"
_FRAGMENT = "fragment of the sentence, not a full translation"
_TRUNCATED = "translation is truncated"
_SPREADSHEET = "cell holds the spreadsheet error '#ERROR!'"
_MISALIGNED = "text is a translation of a different sentence"

# Cells that are not usable translations of their row, found by comparing each
# cell against its Indonesian parallel (see data/README.md). Keyed by language,
# then by sentence id. Ngaju 100-121 all hold translations of ids 0-21, and the
# ten listed ids below 100 hold translations of the id 100 places later. It is
# not a clean swap, since the other ids below 22 are correct and duplicated in
# the 100s, so these rows are dropped rather than repaired.
FLAGGED: Mapping[str, Mapping[int, str]] = {
    "english": {
        **dict.fromkeys((136, 169, 178, 363), _NOTE),
        **dict.fromkeys((190, 300, 302, 303, 304, 316, 392), _FRAGMENT),
    },
    "ngaju": dict.fromkeys(
        (2, 4, 6, 7, 9, 10, 11, 13, 14, 20, *range(100, 122)), _MISALIGNED
    ),
    "banjarese": {
        190: _TRUNCATED,
        256: "garbled, and differs between the MT and sentiment files",
    },
    "toba_batak": {203: _TRUNCATED},
    "balinese": {736: _TRUNCATED},
    "sundanese": {778: _SPREADSHEET},
    "buginese": {270: _SPREADSHEET},
}


@dataclass(frozen=True)
class Sentence:
    """One row of the corpus. ``text`` omits languages whose cell is flagged."""

    id: int
    split: str
    label: str
    text: Mapping[str, str]


@dataclass(frozen=True)
class LexiconEntry:
    """A local word form with its Indonesian headword.

    ``english`` lists every translation of the Indonesian headword, because the
    lexicon only links local words to English through Indonesian. Some of these
    senses may not apply to this particular local form.
    """

    local: str
    indonesian: str
    english: tuple[str, ...]


def load_sentences(
    split: str | None = None,
    languages: Iterable[str] | None = None,
    *,
    drop_flagged: bool = True,
) -> list[Sentence]:
    """Return corpus rows, in file order, with whitespace normalized.

    Args:
        split: "train", "valid" or "test". None returns all three.
        languages: Keep only these languages, and only rows where all of them
            are usable. None keeps every row and every usable language.
        drop_flagged: Leave out the cells listed in ``FLAGGED``. Pass False to
            inspect them.
    """
    splits = SPLITS if split is None else (split,)
    for name in splits:
        if name not in SPLITS:
            raise ValueError(f"Unknown split {name!r}; expected one of {SPLITS}")
    wanted = _check_languages(LANGUAGES if languages is None else languages)

    sentences = []
    for name in splits:
        for sentence_id, label, row in _read_split(name):
            text = {
                language: row[language]
                for language in wanted
                if not (drop_flagged and sentence_id in FLAGGED.get(language, {}))
            }
            if languages is None or len(text) == len(wanted):
                sentences.append(Sentence(sentence_id, name, label, text))
    return sentences


def load_lexicon(language: str) -> list[LexiconEntry]:
    """Return the cleaned sentiment lexicon of a local language.

    Each (local form, Indonesian headword) pair appears once. Forms can be
    multi-word, and one form can belong to several headwords. Polarity is not
    available because NusaX does not record it.
    """
    if language not in LOCAL_LANGUAGES:
        raise ValueError(
            f"No lexicon for {language!r}; expected one of {LOCAL_LANGUAGES}"
        )

    english: dict[str, list[str]] = {}
    for headword, cell in _read_lexicon("english"):
        translations = english.setdefault(headword, [])
        translations.extend(
            form for form in _clean_lexicon_cell(cell) if form not in translations
        )

    pairs: dict[tuple[str, str], None] = {}
    for headword, cell in _read_lexicon(language):
        for form in _clean_lexicon_cell(cell):
            pairs[form, headword] = None
    return [
        LexiconEntry(form, headword, tuple(english[headword]))
        for form, headword in pairs
    ]


def _check_languages(languages: Iterable[str]) -> tuple[str, ...]:
    if isinstance(languages, str):
        languages = (languages,)
    languages = tuple(languages)
    for language in languages:
        if language not in LANGUAGES:
            raise ValueError(
                f"Unknown language {language!r}; expected one of {LANGUAGES}"
            )
    return languages


def _read_split(split: str) -> list[tuple[int, str, dict[str, str]]]:
    """Join the MT file (the text) with a sentiment file (ids and labels).

    The MT file has only a per-split row number, so the two files are joined by
    position, and the Indonesian text is checked on every row to prove it.
    """
    meta = _read_csv(DATA_DIR / "sentiment" / "indonesian" / f"{split}.csv")
    rows = _read_csv(DATA_DIR / "mt" / f"{split}.csv")
    if len(meta) != len(rows):
        raise ValueError(f"{split}: {len(rows)} MT rows but {len(meta)} sentiment rows")

    joined = []
    for meta_row, row in zip(meta, rows):
        text = {language: _normalize(row[language]) for language in LANGUAGES}
        if text["indonesian"] != _normalize(meta_row["text"]):
            raise ValueError(f"{split}: MT row misaligned at id {meta_row['id']}")
        joined.append((int(meta_row["id"]), meta_row["label"], text))
    return joined


def _read_lexicon(language: str) -> list[tuple[str, str]]:
    path = DATA_DIR / "lexicon" / f"{language}.csv"
    return [(_normalize(row["indonesian"]), row[language]) for row in _read_csv(path)]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _normalize(text: str) -> str:
    """Collapse whitespace, including the newlines inside some sentences."""
    return " ".join(text.split())


def _clean_lexicon_cell(cell: str) -> list[str]:
    """Extract the word forms from a lexicon cell.

    Some cells contain more than a word: Indonesian glosses that would pass as
    local words, like "kesel (lelah)"; notes, some with an unclosed parenthesis;
    and several forms in one cell, like "posa/posi". Diacritics are removed
    because every corpus sentence is plain ASCII, while Madurese lexicon forms
    use them, like "bulâ". Folding raises the Madurese single-word forms found
    in the corpus from 203 to 309.
    """
    cell = re.sub(r"\(.*", "", _ascii_fold(_normalize(cell)))
    if re.search(r'[":=]', cell):  # A free-text note, not a word form.
        return []
    forms = (part.strip(" .!?") for part in re.split(r"[,/]", cell))
    return [form for form in forms if form and form != "-"]


def _ascii_fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))
