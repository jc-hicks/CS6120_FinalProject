"""Build RQ2's masked sentences: one word per group, against a matched control.

    python3 -m rq2.masks                 # test split, all ten languages
    python3 -m rq2.masks --split train   # another split

For every sentence and each word group (shared, near-cognate, local-only), one
word of the group is replaced by ``MASK``, and in a second copy of the sentence
one control word is replaced instead. The control comes from the same sentence
and lies outside the group: a word of one of the other two groups, never a name
or a number. It is matched to the masked word on length, within one character,
and among those on position, taking the nearest word. If no word outside the
group is within one character of any group word, two characters are allowed,
and ``tolerance`` records it. If not even that, the sentence is left out for
that group.

The masked word is drawn at random among the group words that have a control
at the lowest tolerance, and ties in position are broken at random. Each draw
uses its own generator, seeded with the project seed and the sentence's
language, id and group, so the choice does not depend on what else is built.

Masking one word per group, not the whole group, is what makes the controls
possible: local-only words are most of a sentence in most languages, which
leaves too few other words to match a whole-group mask. One word also takes the
same amount of text out of every group, so the groups compare directly.

Writes results/rq2/masks.csv, one row per sentence, language and condition
(``shared``, ``shared_control``, ``near_cognate``, ...), which rq2.translate
reads. The condition names are the ones neighbor.stats' masking command
expects.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from neighbor.data import LOCAL_LANGUAGES, load_sentences
from neighbor.translation import load_few_shot
from neighbor.words import GROUPS, Word, label_sentence

MASK = "___"
SEED = 6120             # the project seed, as in neighbor.stats
TOLERANCES = (1, 2)     # length tolerances tried in turn, in characters
CONTROL_SUFFIX = "_control"
OUT = Path("results/rq2/masks.csv")
FIELDS = ["language", "id", "split", "label", "condition", "source",
          "word", "word_index", "word_label", "tolerance"]


@dataclass(frozen=True)
class Choice:
    """The masked word of one group in one sentence, and its control."""

    group: str
    target: Word
    control: Word
    tolerance: int


def choose(words: Sequence[Word], group: str, rng: random.Random) -> Choice | None:
    """Pick one word of ``group`` and a matched control from ``words``, or None."""
    targets = [w for w in words if w.label == group]
    others = [w for w in words if w.label in GROUPS and w.label != group]
    for tolerance in TOLERANCES:
        def matches(target: Word) -> list[Word]:
            return [o for o in others if abs(len(o.text) - len(target.text)) <= tolerance]

        candidates = [t for t in targets if matches(t)]
        if not candidates:
            continue
        target = rng.choice(candidates)
        options = matches(target)
        nearest = min(abs(o.index - target.index) for o in options)
        control = rng.choice([o for o in options if abs(o.index - target.index) == nearest])
        return Choice(group, target, control, tolerance)
    return None


def mask(sentence: str, word: Word) -> str:
    """``sentence`` with ``word`` replaced by MASK."""
    return sentence[:word.start] + MASK + sentence[word.end:]


def rng_for(language: str, sentence_id: int | str, group: str) -> random.Random:
    """The generator for one draw, independent of every other draw."""
    return random.Random(f"{SEED}:{language}:{sentence_id}:{group}")


def build(languages: Iterable[str] = LOCAL_LANGUAGES, split: str | None = "test") -> list[dict]:
    """The rows of masks.csv for ``languages`` and ``split`` (None: all splits)."""
    shot_ids = {s.id for s in load_few_shot()}
    rows = []
    for language in languages:
        for sentence in load_sentences(split, languages=(language, "indonesian", "english")):
            if sentence.id in shot_ids:
                continue
            source = sentence.text[language]
            words = label_sentence(source, sentence.text["indonesian"], sentence.text["english"])
            for group in GROUPS:
                choice = choose(words, group, rng_for(language, sentence.id, group))
                if choice is None:
                    continue
                for condition, word in ((group, choice.target), (group + CONTROL_SUFFIX, choice.control)):
                    rows.append({
                        "language": language, "id": sentence.id, "split": sentence.split,
                        "label": sentence.label, "condition": condition, "source": mask(source, word),
                        "word": word.text, "word_index": word.index, "word_label": word.label,
                        "tolerance": choice.tolerance,
                    })
    return rows


def summary(rows: Sequence[dict]) -> str:
    """Sentences per language and group, and how many needed the wider tolerance."""
    masked = [r for r in rows if not r["condition"].endswith(CONTROL_SUFFIX)]
    counts = Counter((r["language"], r["condition"]) for r in masked)
    wide = Counter((r["language"], r["condition"]) for r in masked if r["tolerance"] > TOLERANCES[0])
    lines = [f"{'language':12} " + " ".join(f"{g:>18}" for g in GROUPS)]
    for language in sorted({r["language"] for r in masked}):
        cells = [f"{counts[language, g]:>5} ({wide[language, g]:>3} at ±{TOLERANCES[-1]})" for g in GROUPS]
        lines.append(f"{language:12} " + " ".join(f"{c:>18}" for c in cells))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", default="test", help="test, valid, train or all (default: test)")
    parser.add_argument("--languages", nargs="+", choices=LOCAL_LANGUAGES, default=list(LOCAL_LANGUAGES))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    rows = build(args.languages, None if args.split == "all" else args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} masked sentences to {args.out}")
    print("Sentences with a masked word and its control, per group:")
    print(summary(rows))


if __name__ == "__main__":
    main()
