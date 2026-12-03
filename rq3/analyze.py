"""Classify RQ3's translations and test whether Indonesian substitutes repair more flips.

Run from the repo root after rq3.translate: python3 -m rq3.analyze

Labels every translation with the validated classifier (neighbor.sentiment),
then, under both flip definitions (rq3.flips):

- flip rates per language and version (original, indonesian, english);
- repairs: among sentences whose original translation flipped, how many each
  substitution fixes, with an exact McNemar test of Indonesian against
  English on the sentences where exactly one of them fixes it;
- breaks: sentences whose original translation was right but a substitution
  flipped.

Two word-level checks use the clean words of each sentence, leaving out
those the sentiment-word review (rq3.review) found carry no sentiment:

- carried: whether every clean word reached the original translation, i.e.
  one of its English equivalents appears in it. Flips should concentrate where
  a word was lost.
- copied: whether the model left a clean word untranslated, copying the local
  word (original) or the Indonesian substitute (indonesian) into the output.
  An English classifier cannot read a copied word, so these are counted apart
  from flips.

Sentences dropped after either review (rq3.review) are labelled like the
rest and marked in the ``dropped`` column, but left out of every count.

Writes results/rq3/translation_labels.csv (one row per translation),
results/rq3/flip_rates.csv and results/rq3/repairs.csv, and prints the tables.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Iterable

from neighbor.data import load_sentences
from neighbor.lexicon import contains, tokenize, tokenize_spans
from rq3 import LANGUAGES
from rq3.flips import PRIMARY, ROBUSTNESS, flipped
from rq3.review import REVIEW, SENTIMENT_REVIEW, dropped, not_sentiment, word_key
from rq3.sample import clean_matches, find_candidates

TRANSLATIONS = Path("results/rq3/translations.csv")
REFERENCES = Path("results/rq3/reference_predictions.csv")
OUT = Path("results/rq3")
CONDITIONS = ("original", "indonesian", "english")
DEFINITIONS = (PRIMARY, ROBUSTNESS)
POOLED = "all"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def carried(words, translation: str) -> bool:
    """Whether every clean word has an English equivalent in the translation."""
    spans = tokenize_spans(translation)
    return all(
        find_candidates(m.match.english, translation, spans, lambda w, p: w.startswith(p))
        for m in words
    )


def copied(words, translation: str, condition: str) -> bool:
    """Whether a clean word appears untranslated: the local form, or the Indonesian substitute."""
    if condition == "english":
        return False
    tokens = tokenize(translation)
    for m in words:
        source = list(m.match.tokens) if condition == "original" else tokenize(m.indonesian.text)
        if contains(tokens, source):
            return True
    return False


def repairs(rows: Iterable[dict], definition: str) -> dict:
    """Repair and break counts for one group of sentences under one definition."""
    by_sentence = defaultdict(dict)
    for row in rows:
        by_sentence[row["language"], row["id"]][row["condition"]] = row[f"flip_{definition}"]
    counts = defaultdict(int)
    for flips in by_sentence.values():
        if len(flips) < len(CONDITIONS) or "" in flips.values():
            continue   # not counted under this definition, or a version missing
        original, ind, eng = (flips[c] == 1 for c in CONDITIONS)
        counts["sentences"] += 1
        if original:
            counts["original flips"] += 1
            counts["repaired indonesian"] += not ind
            counts["repaired english"] += not eng
            counts["only indonesian repairs"] += (not ind) and eng
            counts["only english repairs"] += ind and (not eng)
        else:
            counts["broken indonesian"] += ind
            counts["broken english"] += eng
    counts["mcnemar p"] = mcnemar_exact(counts["only indonesian repairs"], counts["only english repairs"])
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--translations", type=Path, default=TRANSLATIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--device", help="classifier device (default: first available)")
    args = parser.parse_args()

    from neighbor.sentiment import LABELS, SentimentClassifier

    with open(args.translations, newline="") as f:
        translations = list(csv.DictReader(f))
    with open(REFERENCES, newline="") as f:
        reference = {row["id"]: row["predicted"] for row in csv.DictReader(f)}

    sentences = load_sentences()
    no_sentiment = not_sentiment()
    words = defaultdict(list)
    for language in LANGUAGES:
        for m in clean_matches(language, sentences):
            if word_key(m) not in no_sentiment:
                words[language, str(m.sentence.id)].append(m)

    excluded = dropped()
    classifier = SentimentClassifier(device=args.device)
    # Every translation is labelled, dropped or not, so the batches (and the
    # labels) are the same as without the review.
    probs = classifier.probabilities([row["translation"] for row in translations])
    rows = []
    for row, p in zip(translations, probs):
        label = max(p, key=p.get)
        ws = words[row["language"], row["id"]]
        out = {
            **{k: row[k] for k in ("language", "id", "split", "label", "condition", "translation", "stopped")},
            "reference_predicted": reference[row["id"]],
            "predicted": label,
            **{f"p_{l}": f"{p[l]:.4f}" for l in LABELS},
            "carried": int(carried(ws, row["translation"])),
            "copied": int(copied(ws, row["translation"], row["condition"])),
            "dropped": int((row["language"], row["id"]) in excluded),
        }
        for definition in DEFINITIONS:
            f_ = flipped(row["label"], reference[row["id"]], label, definition)
            out[f"flip_{definition}"] = "" if f_ is None else int(f_)
        rows.append(out)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "translation_labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    kept = [r for r in rows if not r["dropped"]]
    left_out = {(r["language"], r["id"]) for r in rows if r["dropped"]}
    print(f"Left out {len(left_out)} sentences dropped after review ({REVIEW.name}, {SENTIMENT_REVIEW.name})\n")
    groups = {language: [r for r in kept if r["language"] == language] for language in LANGUAGES}
    groups[POOLED] = kept
    _write_flip_rates(args.out / "flip_rates.csv", groups)
    _write_repairs(args.out / "repairs.csv", groups, kept)
    _print_word_checks(kept)


def _write_flip_rates(path: Path, groups: dict) -> None:
    print("Flip rates: flips / sentences counted")
    fields = ["definition", "language", "condition", "sentences", "flips", "rate", "copied", "empty", "unstopped"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for definition in DEFINITIONS:
            print(f"\n  {definition}")
            print(f"  {'language':12} " + " ".join(f"{c:>17}" for c in CONDITIONS))
            for language, group in groups.items():
                cells = []
                for condition in CONDITIONS:
                    rs = [r for r in group if r["condition"] == condition]
                    counted = [r for r in rs if r[f"flip_{definition}"] != ""]
                    flips = sum(r[f"flip_{definition}"] == 1 for r in counted)
                    rate = flips / len(counted) if counted else 0.0
                    writer.writerow({
                        "definition": definition, "language": language, "condition": condition,
                        "sentences": len(counted), "flips": flips, "rate": f"{rate:.3f}",
                        "copied": sum(r["copied"] for r in rs),
                        "empty": sum(not r["translation"] for r in rs),
                        "unstopped": sum(r["stopped"] == "0" for r in rs),
                    })
                    cells.append(f"{flips:>4}/{len(counted):<4} {rate:>6.1%}")
                print(f"  {language:12} " + " ".join(f"{c:>17}" for c in cells))


def _write_repairs(path: Path, groups: dict, rows: list) -> None:
    keys = ["sentences", "original flips", "repaired indonesian", "repaired english",
            "only indonesian repairs", "only english repairs", "mcnemar p", "broken indonesian", "broken english"]
    by_label = {f"{POOLED} {label}": [r for r in rows if r["label"] == label]
                for label in ("negative", "neutral", "positive")}
    print("\nRepairs of original flips (only-ind / only-eng are McNemar's discordant pairs)")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["definition", "group", *keys])
        writer.writeheader()
        for definition in DEFINITIONS:
            print(f"\n  {definition}")
            print(f"  {'group':16} {'flips':>5} {'rep ind':>7} {'rep eng':>7} {'only ind':>8} {'only eng':>8} {'p':>6} {'brk ind':>7} {'brk eng':>7}")
            for group, rs in {**groups, **by_label}.items():
                r = repairs(rs, definition)
                writer.writerow({"definition": definition, "group": group,
                                 **{k: (f"{r[k]:.4f}" if k == "mcnemar p" else r.get(k, 0)) for k in keys}})
                print(f"  {group:16} {r.get('original flips', 0):>5} {r.get('repaired indonesian', 0):>7} "
                      f"{r.get('repaired english', 0):>7} {r.get('only indonesian repairs', 0):>8} "
                      f"{r.get('only english repairs', 0):>8} {r['mcnemar p']:>6.3f} "
                      f"{r.get('broken indonesian', 0):>7} {r.get('broken english', 0):>7}")


def _print_word_checks(rows: list) -> None:
    original = [r for r in rows if r["condition"] == "original" and r[f"flip_{PRIMARY}"] != ""]
    print(f"\nOriginal translations, {PRIMARY}: flip rate by whether every clean word was carried")
    for value, name in ((1, "carried"), (0, "lost")):
        rs = [r for r in original if r["carried"] == value]
        flips = sum(r[f"flip_{PRIMARY}"] == 1 for r in rs)
        print(f"  {name:8} {flips:>4}/{len(rs):<4} {flips / len(rs) if rs else 0:6.1%}")
    print("\nTranslations with a clean word left untranslated (copied)")
    for condition in ("original", "indonesian"):
        rs = [r for r in rows if r["condition"] == condition]
        n = sum(r["copied"] for r in rs)
        print(f"  {condition:10} {n:>4}/{len(rs):<4} {n / len(rs) if rs else 0:6.1%}")


if __name__ == "__main__":
    main()
