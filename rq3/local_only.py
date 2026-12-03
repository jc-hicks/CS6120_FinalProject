"""Check with RQ2's word labeler whether flips go with local-only words.

Run from the repo root after rq3.analyze: python3 -m rq3.local_only

The lost-word check in rq3.analyze sees only lexicon words, and the lexicon
has no entry for some common sentiment words, such as Indonesian "enak"
('tasty'), so their local equivalents are never matched. RQ2's labeler
(neighbor.words) labels every word of a sentence instead: shared with the
Indonesian parallel, near-cognate or local-only, leaving out names and numbers.
For the original translations, this asks whether sentences that flipped have a
larger share of local-only words than sentences that did not.

Languages differ both in their share of local-only words (Minangkabau lowest,
Buginese highest) and in how often they flip, so sentences are compared only
with others of the same language: a stratified permutation test shuffles the
flips among each language's sentences.

Two samples, under both flip definitions (rq3.flips):

- every sentence counted;
- sentences whose clean words all reached the translation (``carried`` in
  rq3.analyze), so a flip there did not come from a lost lexicon word.

Reads results/rq3/translation_labels.csv and writes results/rq3/local_only.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Sequence

from neighbor.data import load_sentences
from neighbor.words import GROUPS, LOCAL_ONLY, label_sentence
from rq3 import LANGUAGES
from rq3.flips import PRIMARY, ROBUSTNESS

LABELS = Path("results/rq3/translation_labels.csv")
OUT = Path("results/rq3/local_only.csv")
PERMUTATIONS = 10_000
SEED = 6120
POOLED = "all"
SAMPLES = {
    "all counted": lambda row: True,
    "clean words carried": lambda row: row["carried"] == "1",
}


def local_only_share(local: str, indonesian: str, english: str | None = None) -> float:
    """The fraction of a sentence's words that RQ2's labeler calls local-only.

    Names and numbers are left out, as they are from RQ2's groups.
    """
    labels = [w.label for w in label_sentence(local, indonesian, english) if w.label in GROUPS]
    return sum(label == LOCAL_ONLY for label in labels) / len(labels) if labels else 0.0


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    args = parser.parse_args()

    sentences = {row.id: row for row in load_sentences()}
    with open(args.labels, newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["condition"] == "original"]
    for row in rows:
        s = sentences[int(row["id"])]
        row["share"] = local_only_share(s.text[row["language"]], s.text["indonesian"], s.text.get("english"))

    fields = ["definition", "sample", "language", "sentences", "flips",
              "share flipped", "share not flipped", "difference", "p"]
    results = []
    for definition in (PRIMARY, ROBUSTNESS):
        for sample, keep in SAMPLES.items():
            counted = [r for r in rows if r[f"flip_{definition}"] != "" and keep(r)]
            strata = {}
            for language in LANGUAGES:
                rs = [r for r in counted if r["language"] == language]
                strata[language] = ([r["share"] for r in rs], [int(r[f"flip_{definition}"]) for r in rs])
            for language, (values, flips) in strata.items():
                flipped = [v for v, f in zip(values, flips) if f]
                other = [v for v, f in zip(values, flips) if not f]
                difference, p = stratified_permutation([(values, flips)], args.permutations)
                results.append({
                    "definition": definition, "sample": sample, "language": language,
                    "sentences": len(values), "flips": len(flipped),
                    "share flipped": _mean(flipped), "share not flipped": _mean(other),
                    "difference": difference, "p": p,
                })
            # Pooled shares would mix languages, so only the within-language
            # difference is given for all languages together.
            difference, p = stratified_permutation(list(strata.values()), args.permutations)
            results.append({
                "definition": definition, "sample": sample, "language": POOLED,
                "sentences": sum(len(v) for v, _ in strata.values()),
                "flips": sum(sum(f) for _, f in strata.values()),
                "share flipped": None, "share not flipped": None, "difference": difference, "p": p,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: "" if v is None else f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    _print(results)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _print(results: list[dict]) -> None:
    print("Share of local-only words (RQ2 labeler), original translations: flipped vs not flipped,")
    print("compared within each language (stratified permutation test)")
    for definition in (PRIMARY, ROBUSTNESS):
        for sample in SAMPLES:
            print(f"\n  {definition}, {sample}")
            print(f"  {'language':12} {'flips':>9} {'flipped':>8} {'not':>6} {'diff':>7} {'p':>7}")
            for r in results:
                if (r["definition"], r["sample"]) != (definition, sample):
                    continue
                cells = [_fmt(r["share flipped"], "8.1%"), _fmt(r["share not flipped"], "6.1%"),
                         _fmt(r["difference"], "+7.1%"), _fmt(r["p"], "7.4f")]
                print(f"  {r['language']:12} {r['flips']:>4}/{r['sentences']:<4} " + " ".join(cells))


def _fmt(value: float | None, spec: str) -> str:
    width = int(spec.lstrip("+").split(".")[0])
    return " " * width if value is None else format(value, spec)


if __name__ == "__main__":
    main()
