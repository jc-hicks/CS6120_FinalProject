"""Check with RQ2's word labeler whether flips go with local-only words.

Run from the repo root after rq3.analyze:

    python3 -m rq3.local_only                    # the clean sample
    python3 -m rq3.local_only --all-sentences    # every sentence, after rq3.translate --all-sentences

The lost-word check in rq3.analyze sees only lexicon words, and the lexicon
has no entry for some common sentiment words, such as Indonesian "enak"
('tasty'), so their local equivalents are never matched. RQ2's labeler
(neighbor.words) labels every word of a sentence instead: shared with the
Indonesian parallel, near-cognate or local-only, leaving out names and numbers.
For the original translations, this asks whether sentences that flipped have a
larger share of local-only words than sentences that did not.

Languages differ both in their share of local-only words (Minangkabau lowest,
Buginese highest) and in how often they flip, and neutral sentences flip more
often than the others, so a sentence is compared only with others of the same
language and gold label: a stratified permutation test shuffles the flips
within each language and label.

Samples, each under both flip definitions (rq3.flips):

- the clean sample: every sentence counted, and the sentences whose clean
  words all reached the translation (``carried`` in rq3.analyze), so a flip
  there did not come from a lost lexicon word. Sentences dropped after either
  review (rq3.review) are left out. Reads
  results/rq3/translation_labels.csv and writes results/rq3/local_only.csv.
- with --all-sentences: every sentence, and the sentences outside the clean
  sample, which the lexicon checks never see. Sentences dropped in the
  sentiment-word review count as outside, since none of their clean words
  carries sentiment. Labels the translations in
  results/original_translations.csv with the classifier, reusing the labels
  in translation_labels.csv for the clean sample, and writes them to
  results/rq3/all_sentences_labels.csv and the comparison to
  results/rq3/local_only_all_sentences.csv. Shorter sentences flip more
  often, so it repeats both comparisons holding length fixed too: sentences
  are also split into thirds by word count within each language.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Sequence

from neighbor.data import load_sentences
from neighbor.words import GROUPS, LOCAL_ONLY, label_sentence
from rq3 import LANGUAGES
from rq3.flips import PRIMARY, ROBUSTNESS, flipped
from rq3.review import sentiment_drops

CLEAN_LABELS = Path("results/rq3/translation_labels.csv")
ALL_TRANSLATIONS = Path("results/original_translations.csv")
REFERENCES = Path("results/rq3/reference_predictions.csv")
VARIANTS = Path("results/rq3/variants.csv")
OUT = Path("results/rq3/local_only.csv")
ALL_LABELS = Path("results/rq3/all_sentences_labels.csv")
ALL_OUT = Path("results/rq3/local_only_all_sentences.csv")
DEFINITIONS = (PRIMARY, ROBUSTNESS)
PERMUTATIONS = 10_000
SEED = 6120
POOLED = "all"
CLEAN_SAMPLES = {
    "all counted": lambda row: True,
    "clean words carried": lambda row: row["carried"] == "1",
}
ALL_SAMPLES = {
    "all sentences": lambda row: True,
    "outside the clean sample": lambda row: row["clean"] == "0",
}


def group_labels(local: str, indonesian: str, english: str | None = None) -> list[str]:
    """RQ2's label for each word of a sentence, leaving out names and numbers."""
    return [w.label for w in label_sentence(local, indonesian, english) if w.label in GROUPS]


def local_only_share(local: str, indonesian: str, english: str | None = None) -> float:
    """The fraction of a sentence's words that RQ2's labeler calls local-only.

    Names and numbers are left out, as they are from RQ2's groups.
    """
    return _share(group_labels(local, indonesian, english))


def _share(labels: Sequence[str]) -> float:
    return sum(label == LOCAL_ONLY for label in labels) / len(labels) if labels else 0.0


def length_terciles(rows: list[dict]) -> dict[tuple[str, str], int]:
    """Each sentence's third (0, 1 or 2) by word count, among its own language's sentences."""
    by_language = defaultdict(list)
    for r in rows:
        by_language[r["language"]].append(r["words"])
    cuts = {}
    for language, counts in by_language.items():
        counts = sorted(counts)
        cuts[language] = (counts[len(counts) // 3], counts[2 * len(counts) // 3])
    result = {}
    for r in rows:
        low, high = cuts[r["language"]]
        result[r["language"], r["id"]] = 0 if r["words"] <= low else 1 if r["words"] <= high else 2
    return result


def stratified_permutation(
    strata: Sequence[tuple[Sequence[float], Sequence[int]]],
    permutations: int = PERMUTATIONS,
    seed: int = SEED,
) -> tuple[float | None, float | None]:
    """Compare a value between flipped and other sentences, within strata.

    Each stratum is (values, flips), with flips 0 or 1. Returns the difference
    in mean value, flipped minus not flipped, averaged over strata with weights
    k(n - k)/n for k flips among n sentences, and a two-sided p-value from
    shuffling the flips within each stratum. Strata with no flips, or nothing
    but flips, carry no information and are skipped; if every stratum is like
    that, both results are None.
    """
    informative = []
    for values, flips in strata:
        n, k = len(values), sum(flips)
        if 0 < k < n:
            informative.append((list(values), k, sum(v for v, f in zip(values, flips) if f), sum(values) / n))
    if not informative:
        return None, None

    # Sum over strata of (values of the flipped) minus its expectation. Its
    # deviation equals the weighted difference times the sum of weights.
    def deviation(totals):
        return sum(total - k * mean for (_, k, _, mean), total in zip(informative, totals))

    observed = deviation([total for _, _, total, _ in informative])
    weights = sum(k * (len(values) - k) / len(values) for values, k, _, _ in informative)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        totals = [sum(rng.sample(values, k)) for values, k, _, _ in informative]
        extreme += abs(deviation(totals)) >= abs(observed) - 1e-12
    return observed / weights, (1 + extreme) / (1 + permutations)


def compare(
    rows: list[dict],
    samples: dict[str, Callable],
    permutations: int = PERMUTATIONS,
    stratum: Callable[[dict], tuple] = lambda r: (r["language"], r["label"]),
) -> list[dict]:
    """Flipped against other sentences, per language and pooled, within each ``stratum``.

    Each row needs language, label, share and flip_<definition> ("", "0" or
    "1"). Strata default to language and gold label.
    """
    present = {r["language"] for r in rows}
    languages = [l for l in LANGUAGES if l in present] + sorted(present - set(LANGUAGES))
    results = []
    for definition in DEFINITIONS:
        column = f"flip_{definition}"
        for sample, keep in samples.items():
            counted = [r for r in rows if r[column] != "" and keep(r)]
            for language in [*languages, POOLED]:
                rs = counted if language == POOLED else [r for r in counted if r["language"] == language]
                strata = defaultdict(lambda: ([], []))
                for r in rs:
                    values, flips = strata[stratum(r)]
                    values.append(r["share"])
                    flips.append(int(r[column]))
                difference, p = stratified_permutation(list(strata.values()), permutations)
                flipped_ = [r["share"] for r in rs if r[column] == "1"]
                other = [r["share"] for r in rs if r[column] == "0"]
                # Pooled shares would mix languages, so only the within-language
                # difference is given for all languages together.
                pooled = language == POOLED
                results.append({
                    "definition": definition, "sample": sample, "language": language,
                    "sentences": len(rs), "flips": len(flipped_),
                    "share flipped": None if pooled else _mean(flipped_),
                    "share not flipped": None if pooled else _mean(other),
                    "difference": difference, "p": p,
                })
    return results


def label_all_sentences(translations: Path, clean_labels: Path, device: str | None = None) -> list[dict]:
    """Classifier labels and flips for every original translation.

    Sentences already labelled by rq3.analyze keep those labels, so the clean
    sample matches the rest of RQ3's results; the others are labelled here.
    """
    with open(clean_labels, newline="") as f:
        known = {(r["language"], r["id"]): r for r in csv.DictReader(f) if r["condition"] == "original"}
    with open(REFERENCES, newline="") as f:
        reference = {r["id"]: r["predicted"] for r in csv.DictReader(f)}
    with open(VARIANTS, newline="") as f:
        clean = {(r["language"], r["id"]) for r in csv.DictReader(f)} - sentiment_drops()
    with open(translations, newline="") as f:
        rows = list(csv.DictReader(f))

    new = [r for r in rows if (r["language"], r["id"]) not in known]
    probabilities = {}
    if new:
        from neighbor.sentiment import SentimentClassifier

        classifier = SentimentClassifier(device=device)
        for r, p in zip(new, classifier.probabilities([r["translation"] for r in new])):
            probabilities[r["language"], r["id"]] = p

    labelled = []
    for r in rows:
        k = (r["language"], r["id"])
        out = {f: r[f] for f in ("language", "id", "split", "label", "translation", "stopped")}
        out["reference_predicted"] = reference[r["id"]]
        if k in known:
            out["predicted"] = known[k]["predicted"]
            out.update({c: known[k][c] for c in ("p_negative", "p_neutral", "p_positive")})
            out["labelled_by"] = "rq3.analyze"
        else:
            p = probabilities[k]
            out["predicted"] = max(p, key=p.get)
            out.update({f"p_{l}": f"{v:.4f}" for l, v in p.items()})
            out["labelled_by"] = "rq3.local_only"
        out["clean"] = str(int(k in clean))
        for definition in DEFINITIONS:
            f_ = flipped(out["label"], out["reference_predicted"], out["predicted"], definition)
            out[f"flip_{definition}"] = "" if f_ is None else str(int(f_))
        labelled.append(out)
    return labelled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--all-sentences", action="store_true",
                        help="every sentence in results/original_translations.csv, not just the clean sample")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--device", help="classifier device for --all-sentences (default: first available)")
    args = parser.parse_args()

    if args.all_sentences:
        rows = label_all_sentences(ALL_TRANSLATIONS, CLEAN_LABELS, args.device)
        _write(ALL_LABELS, rows)
        samples, out = ALL_SAMPLES, args.out or ALL_OUT
    else:
        # Sentences dropped after either review (rq3.review) are left out.
        with open(CLEAN_LABELS, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["condition"] == "original" and r.get("dropped") != "1"]
        samples, out = CLEAN_SAMPLES, args.out or OUT

    sentences = {row.id: row for row in load_sentences()}
    for row in rows:
        s = sentences[int(row["id"])]
        labels = group_labels(s.text[row["language"]], s.text["indonesian"], s.text.get("english"))
        row["share"], row["words"] = _share(labels), len(labels)

    results = compare(rows, samples, args.permutations)
    if args.all_sentences:
        # Shorter sentences flip more often; check that length does not explain the result.
        terciles = length_terciles(rows)
        samples = {**samples, **{f"{name}, length held fixed": keep for name, keep in samples.items()}}
        results += compare(
            rows, {name: keep for name, keep in samples.items() if name.endswith("length held fixed")},
            args.permutations, lambda r: (r["language"], r["label"], terciles[r["language"], r["id"]]),
        )
    _write(out, [{k: "" if v is None else f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()}
                 for r in results])
    _print(results, samples)


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _print(results: list[dict], samples: dict) -> None:
    print("Share of local-only words (RQ2 labeler), original translations: flipped vs not flipped.")
    print("The difference compares sentences of the same language and gold label (stratified permutation test).")
    for definition in DEFINITIONS:
        for sample in samples:
            print(f"\n  {definition}, {sample}")
            print(f"  {'language':12} {'flips':>10} {'flipped':>8} {'not':>6} {'diff':>7} {'p':>7}")
            for r in results:
                if (r["definition"], r["sample"]) != (definition, sample):
                    continue
                cells = [_fmt(r["share flipped"], "8.1%"), _fmt(r["share not flipped"], "6.1%"),
                         _fmt(r["difference"], "+7.1%"), _fmt(r["p"], "7.4f")]
                print(f"  {r['language']:12} {r['flips']:>4}/{r['sentences']:<5} " + " ".join(cells))


def _fmt(value: float | None, spec: str) -> str:
    width = int(spec.lstrip("+").split(".")[0])
    return " " * width if value is None else format(value, spec)


if __name__ == "__main__":
    main()
