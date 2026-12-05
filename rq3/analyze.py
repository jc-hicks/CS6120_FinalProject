"""Classify RQ3's translations and test whether Indonesian substitutes repair more flips.

Run from the repo root after rq3.translate: python3 -m rq3.analyze
For the second model: python3 -m rq3.analyze --model qwen3-4b, which reads
and writes results/rq3/qwen3-4b/ instead (rq3.results_dir).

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
results/rq3/statistics.csv holds the remaining tests, from neighbor.stats:
the difference in repair rates with a 95% Wald interval for paired
proportions, each substitution's flip rate against the original's and the two
against each other (exact McNemar), and the flip rate where a clean word was
lost against where all were carried (exact Fisher), per language and pooled,
and the corpus chrF++ of the original translations against NusaX's English
references, a measure of how well the model translates each language.

repairs.csv also repeats the pooled comparison on the sentences whose three
translations all ended within the token limit ("all stopped"), since a
translation that runs to the limit is often the model looping, not translating.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from neighbor.data import load_sentences
from neighbor.lexicon import contains, tokenize, tokenize_spans
from neighbor.stats import Estimate, fisher_exact, mcnemar_exact, paired_proportion_difference
from neighbor.translation import DEFAULT_MODEL, MODELS
from rq3 import LANGUAGES, results_dir
from rq3.flips import PRIMARY, ROBUSTNESS, flipped
from rq3.review import REVIEW, SENTIMENT_REVIEW, dropped, not_sentiment, word_key
from rq3.sample import clean_matches, find_candidates

TRANSLATIONS = Path("results/rq3/translations.csv")
REFERENCES = Path("results/rq3/reference_predictions.csv")
OUT = Path("results/rq3")
CONDITIONS = ("original", "indonesian", "english")
DEFINITIONS = (PRIMARY, ROBUSTNESS)
POOLED = "all"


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


def paired_flips(rows: Iterable[dict], definition: str) -> list[tuple[bool, bool, bool]]:
    """(original, indonesian, english) flips of each sentence counted under a definition.

    Sentences not counted under the definition, or missing a version, are left out.
    """
    by_sentence = defaultdict(dict)
    for row in rows:
        by_sentence[row["language"], row["id"]][row["condition"]] = row[f"flip_{definition}"]
    return [tuple(flips[c] == 1 for c in CONDITIONS) for flips in by_sentence.values()
            if len(flips) == len(CONDITIONS) and "" not in flips.values()]


def repairs(rows: Iterable[dict], definition: str) -> dict:
    """Repair and break counts for one group of sentences under one definition."""
    counts = defaultdict(int)
    for original, ind, eng in paired_flips(rows, definition):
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


def statistics(rows: list[dict], definition: str) -> list[dict]:
    """The tests beyond repairs.csv, under one definition. Rates are fractions."""
    out = []

    def add(comparison: str, group: str, e: Estimate, counts: str) -> None:
        out.append({"definition": definition, "comparison": comparison, "group": group,
                    "value": e.value, "low": e.low, "high": e.high, "p": e.p, "counts": counts})

    flips = paired_flips(rows, definition)
    n = len(flips)
    flipped = [f for f in flips if f[0]]
    only_ind = sum(not i and e for _, i, e in flipped)
    only_eng = sum(i and not e for _, i, e in flipped)
    repaired = {k: sum(not f[k] for f in flipped) for k in (1, 2)}
    add("repair rate: indonesian - english", POOLED,
        paired_proportion_difference(only_ind, only_eng, len(flipped)),
        f"{repaired[1]} vs {repaired[2]} of {len(flipped)} flips")
    for k, name in ((1, "indonesian"), (2, "english")):
        broken = sum(not f[0] and f[k] for f in flips)
        add(f"flip rate: {name} - original", POOLED, paired_proportion_difference(broken, repaired[k], n),
            f"{repaired[k]} repaired, {broken} broken, of {n}")
    flip_ind = sum(i and not e for _, i, e in flips)
    flip_eng = sum(e and not i for _, i, e in flips)
    add("flip rate: indonesian - english", POOLED, paired_proportion_difference(flip_ind, flip_eng, n),
        f"{flip_ind} flip only with indonesian, {flip_eng} only with english, of {n}")

    original = [r for r in rows if r["condition"] == "original" and r[f"flip_{definition}"] != ""]
    for language in (*LANGUAGES, POOLED):
        rs = original if language == POOLED else [r for r in original if r["language"] == language]
        lost = [r[f"flip_{definition}"] == 1 for r in rs if not r["carried"]]
        kept = [r[f"flip_{definition}"] == 1 for r in rs if r["carried"]]
        if lost and kept:
            a, c = sum(lost), sum(kept)
            add("flip rate: lost - carried", language,
                Estimate(a / len(lost) - c / len(kept), p=fisher_exact(a, len(lost) - a, c, len(kept) - c)),
                f"{a}/{len(lost)} vs {c}/{len(kept)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL,
                        help="whose translations to analyse; sets the default --translations and --out")
    parser.add_argument("--translations", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", help="classifier device (default: first available)")
    args = parser.parse_args()
    args.out = args.out or results_dir(args.model)
    args.translations = args.translations or results_dir(args.model) / TRANSLATIONS.name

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
    references = {str(s.id): s.text["english"] for s in sentences if "english" in s.text}
    _write_statistics(args.out / "statistics.csv", kept, references)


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
    ran_on = {(r["language"], r["id"]) for r in rows if r["stopped"] == "0"}
    by_label[f"{POOLED} stopped"] = [r for r in rows if (r["language"], r["id"]) not in ran_on]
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


def translation_quality(rows: list[dict], references: dict[str, str]) -> list[dict]:
    """Corpus chrF++ of the original translations, per language and pooled."""
    from neighbor.stats import chrf_statistics

    original = [r for r in rows if r["condition"] == "original"]
    out = []
    for language in (*LANGUAGES, POOLED):
        rs = original if language == POOLED else [r for r in original if r["language"] == language]
        if not rs:
            continue
        stats, score = chrf_statistics([r["translation"] for r in rs], [references[r["id"]] for r in rs])
        out.append({"definition": "", "comparison": "chrF++ of original translations", "group": language,
                    "value": score(stats.sum(0)), "low": None, "high": None, "p": None,
                    "counts": f"{len(rs)} sentences"})
    return out


def _write_statistics(path: Path, rows: list, references: dict[str, str]) -> None:
    quality = translation_quality(rows, references)
    results = [r for definition in DEFINITIONS for r in statistics(rows, definition)] + quality
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        for r in results:
            writer.writerow({**r, **{k: "" if r[k] is None else f"{r[k]:.4f}" for k in ("value", "low", "high")},
                             "p": "" if r["p"] is None else f"{r['p']:.4g}"})
    print("\nchrF++ of the original translations: " + ", ".join(f"{r['group']} {r['value']:.1f}" for r in quality))
    print(f"\nOther tests ({path.name}), {PRIMARY}: difference, 95% interval, p")
    for r in results:
        if r["definition"] == PRIMARY:
            interval = "" if r["low"] is None else f"({100 * r['low']:+.1f}, {100 * r['high']:+.1f})"
            print(f"  {r['comparison']:34} {r['group']:12} {100 * r['value']:+6.1f} pts {interval:16} "
                  f"p = {r['p']:.2g}   {r['counts']}")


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
