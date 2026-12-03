"""Shared statistics for RQ1, RQ2 and RQ3.

    from neighbor import stats

Every function takes plain sequences (lists or NumPy arrays), so it does not
depend on how an experiment stores its results. Randomized methods take a
seed, by default the project's 6120, so their results are reproducible.

Intervals and tests on resampled sentences or words:

- bootstrap(statistic, n): percentile bootstrap of any statistic of n items.
  Items can be resampled within strata (keeping each language's size) or in
  clusters (the same NusaX sentence in several languages moves together).
- paired_bootstrap(a, b): difference of mean per-item scores.
- corpus_bootstrap(stats_a, stats_b, score): difference of a corpus-level
  metric recomputed on each resample from summed per-sentence statistics, as
  in Koehn (2004). chrf_statistics() gives these for chrF++ (sacreBLEU).
- masking_effect(references, baseline, masked, control): RQ2. The chrF++ drop
  when a word group is masked, the drop under its matched random control, and
  their difference, all on the same sentences and the same resamples.

The bootstrap p-value tests whether a difference is 0 by inverting the
percentile interval: it is below 1 - level exactly when the interval excludes
0. It is given only for differences (``null``).

Counts and ranks:

- wilson(k, n): Wilson score interval for a proportion.
- paired_proportion_difference(b, c, n): Wald interval for the difference of
  two paired proportions, with the exact McNemar p-value.
- mcnemar_exact(b, c), fisher_exact(a, b, c, d): exact two-sided tests.
- spearman(x, y), rank_correlation(x, y): Spearman's rho, with an exact
  permutation p-value for up to 10 pairs (RQ1's ten languages) and a Monte
  Carlo one beyond.
- holm(pvalues): Holm-Bonferroni adjusted p-values for a family of tests.

The command line runs the RQ1 and RQ2 analyses on CSV files (formats in the
README):

    python3 -m neighbor.stats masking results/original_translations.csv results/rq2/masked.csv
    python3 -m neighbor.stats correlation results/rq1/peaks.csv --x closeness --y peak_layer

chrF++ needs ``pip install sacrebleu``; everything else needs only NumPy.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Hashable, Mapping, Sequence

import numpy as np

SEED = 6120
RESAMPLES = 10_000
LEVEL = 0.95
EXACT_MAX = 10          # rank_correlation enumerates all n! orders up to this n
PERMUTATIONS = 100_000  # Monte Carlo orders beyond it


@dataclass(frozen=True)
class Estimate:
    """A value with an optional interval (low, high) and p-value."""

    value: float
    low: float | None = None
    high: float | None = None
    p: float | None = None


# --- bootstrap -----------------------------------------------------------------

def _resampler(n: int, strata: Sequence[Hashable] | None, clusters: Sequence[Hashable] | None,
               rng: np.random.Generator) -> Callable[[], np.ndarray]:
    """A function drawing one bootstrap sample of item indices."""
    if strata is None and clusters is None:
        return lambda: rng.integers(0, n, n)
    if strata is not None and len(strata) != n or clusters is not None and len(clusters) != n:
        raise ValueError("strata and clusters need one entry per item")
    cluster_ids = list(range(n)) if clusters is None else list(clusters)
    keys = {c: i for i, c in enumerate(dict.fromkeys(cluster_ids))}
    cluster = np.array([keys[c] for c in cluster_ids])
    stratum_of = {}
    for item, c in enumerate(cluster):
        s = None if strata is None else strata[item]
        if stratum_of.setdefault(c, s) != s:
            raise ValueError("every cluster must lie within one stratum")
    by_stratum = {}
    for c, s in stratum_of.items():
        by_stratum.setdefault(s, []).append(c)
    by_stratum = [np.array(cs) for cs in by_stratum.values()]
    order = np.argsort(cluster, kind="stable")
    sizes = np.bincount(cluster)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])

    def draw() -> np.ndarray:
        chosen = np.concatenate([rng.choice(cs, size=len(cs)) for cs in by_stratum])
        size = sizes[chosen]
        offsets = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
        return order[np.repeat(starts[chosen], size) + offsets]

    return draw


def _summarize(value: float, samples: np.ndarray, level: float, null: float | None) -> Estimate:
    samples = samples[~np.isnan(samples)]
    if len(samples) == 0:
        return Estimate(value)
    low, high = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    p = None
    if null is not None:
        tail = min((samples <= null).sum(), (samples >= null).sum())
        p = min(1.0, 2 * (tail + 1) / (len(samples) + 1))
    return Estimate(float(value), float(low), float(high), p)


def bootstrap(
    statistic: Callable[[np.ndarray], float | Mapping[str, float]],
    n: int,
    *,
    strata: Sequence[Hashable] | None = None,
    clusters: Sequence[Hashable] | None = None,
    null: float | None = None,
    resamples: int = RESAMPLES,
    level: float = LEVEL,
    seed: int = SEED,
) -> Estimate | dict[str, Estimate]:
    """Percentile bootstrap of a statistic of n items.

    Args:
        statistic: takes an array of item indices (with repeats) and returns a
            number, or a dict of numbers to estimate several statistics on the
            same resamples. Called once on all items for the estimate.
        n: number of items.
        strata: one key per item; items are resampled within each stratum,
            so every resample keeps each stratum's size.
        clusters: one key per item; whole clusters are resampled, keeping
            their items together. A cluster must lie within one stratum.
        null: the value a difference is tested against (usually 0), for a
            two-sided p-value. None gives no p-value.
        resamples, level, seed: number of resamples, interval coverage, seed.
            The same seed and items give the same resamples, so separate
            calls on the same sentences are paired with each other.

    Returns:
        An Estimate, or a dict of them if ``statistic`` returns a dict.
    """
    value = statistic(np.arange(n))
    draw = _resampler(n, strata, clusters, np.random.default_rng(seed))
    if isinstance(value, Mapping):
        samples = {k: np.empty(resamples) for k in value}
        for i in range(resamples):
            for k, v in statistic(draw()).items():
                samples[k][i] = v
        return {k: _summarize(value[k], samples[k], level, null) for k in value}
    samples = np.array([statistic(draw()) for _ in range(resamples)], dtype=float)
    return _summarize(value, samples, level, null)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], **kwargs) -> Estimate:
    """mean(a) - mean(b) over paired items, with a bootstrap interval and p-value.

    Takes bootstrap()'s keyword arguments (strata, clusters, resamples, ...).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must be paired item by item")
    difference = a - b
    return bootstrap(lambda idx: difference[idx].mean(), len(a), null=0.0, **kwargs)


def corpus_bootstrap(stats_a: np.ndarray, stats_b: np.ndarray,
                     score: Callable[[np.ndarray], float], **kwargs) -> Estimate:
    """score(A) - score(B) for a corpus-level metric, recomputed on each resample.

    Args:
        stats_a, stats_b: per-sentence sufficient statistics, one row per
            sentence, paired row by row (chrf_statistics gives them).
        score: the metric of a column-wise sum of statistics.
        kwargs: bootstrap()'s keyword arguments.
    """
    stats_a, stats_b = np.asarray(stats_a), np.asarray(stats_b)
    if len(stats_a) != len(stats_b):
        raise ValueError("stats_a and stats_b must be paired sentence by sentence")
    return bootstrap(lambda idx: score(stats_a[idx].sum(0)) - score(stats_b[idx].sum(0)),
                     len(stats_a), null=0.0, **kwargs)


def chrf_statistics(hypotheses: Sequence[str], references: Sequence[str],
                    word_order: int = 2) -> tuple[np.ndarray, Callable[[np.ndarray], float]]:
    """Per-sentence chrF++ statistics and the function scoring their sum.

    word_order=2 is chrF++ (character 6-grams and word bigrams), sacreBLEU's
    defaults otherwise. score(stats.sum(0)) equals sacreBLEU's corpus score.
    """
    from sacrebleu.metrics import CHRF

    metric = CHRF(word_order=word_order)
    stats = np.array(metric._extract_corpus_statistics(list(hypotheses), [list(references)]), dtype=np.int64)
    return stats, lambda total: metric._compute_score_from_stats(list(total)).score


@dataclass(frozen=True)
class MaskingEffect:
    """RQ2: what masking a word group costs, against its matched control."""

    sentences: int
    baseline: float         # corpus chrF++ of the unmasked translations
    masked: float           # with the group masked
    control: float          # with the matched random words masked
    drop: Estimate          # baseline - masked
    control_drop: Estimate  # baseline - control
    effect: Estimate        # drop - control_drop, i.e. control - masked


def masking_effect(references: Sequence[str], baseline: Sequence[str], masked: Sequence[str],
                   control: Sequence[str], **kwargs) -> MaskingEffect:
    """chrF++ drops from masking a word group and its control, paired by sentence.

    The four sequences hold one entry per sentence, in the same order. All
    three drops come from the same resamples, so effect = drop - control_drop
    holds in every resample. Takes bootstrap()'s keyword arguments; to pool
    languages, pass clusters=sentence ids so each NusaX sentence is resampled
    with all its languages.
    """
    if not len(references) == len(baseline) == len(masked) == len(control):
        raise ValueError("references and the three translations must be paired by sentence")
    base, score = chrf_statistics(baseline, references)
    mask, _ = chrf_statistics(masked, references)
    ctrl, _ = chrf_statistics(control, references)

    def statistic(idx):
        b, m, c = score(base[idx].sum(0)), score(mask[idx].sum(0)), score(ctrl[idx].sum(0))
        return {"drop": b - m, "control_drop": b - c, "effect": c - m}

    estimates = bootstrap(statistic, len(references), null=0.0, **kwargs)
    return MaskingEffect(
        len(references), score(base.sum(0)), score(mask.sum(0)), score(ctrl.sum(0)),
        estimates["drop"], estimates["control_drop"], estimates["effect"],
    )


# --- counts ----------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_proportion_difference(b: int, c: int, n: int, level: float = LEVEL) -> Estimate:
    """Difference of two paired proportions, (b - c) / n, with a Wald interval.

    Of n paired items, b are counted by the first measure only and c by the
    second only. The p-value is the exact McNemar test.
    """
    if n == 0:
        return Estimate(0.0, p=1.0)
    difference = (b - c) / n
    se = math.sqrt(max(0.0, b + c - (b - c) ** 2 / n)) / n
    z = NormalDist().inv_cdf((1 + level) / 2)
    return Estimate(difference, difference - z * se, difference + z * se, mcnemar_exact(b, c))


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for the table [[a, b], [c, d]].

    Sums the probabilities of all tables with the same margins that are no
    more likely than the observed one.
    """
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2

    def log_p(x: int) -> float:
        return (_log_comb(row1, x) + _log_comb(row2, col1 - x) - _log_comb(total, col1))

    observed = log_p(a)
    p = sum(math.exp(log_p(x)) for x in range(max(0, col1 - row2), min(col1, row1) + 1)
            if log_p(x) <= observed + 1e-7)
    return min(1.0, p)


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


# --- ranks -----------------------------------------------------------------------

def _ranks(x: Sequence[float]) -> np.ndarray:
    """Ranks from 1, ties given their average rank."""
    x = np.asarray(x, dtype=float)
    ranks = np.empty(len(x))
    ranks[np.argsort(x, kind="stable")] = np.arange(1, len(x) + 1)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inverse, weights=ranks) / counts)[inverse]


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's rho: the Pearson correlation of the ranks. NaN if either is constant."""
    if len(x) != len(y):
        raise ValueError("x and y must be paired")
    rx, ry = _ranks(x), _ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = math.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / denominator) if denominator else float("nan")


def rank_correlation(x: Sequence[float], y: Sequence[float], *, exact_max: int = EXACT_MAX,
                     permutations: int = PERMUTATIONS, seed: int = SEED) -> Estimate:
    """Spearman's rho with a two-sided permutation p-value.

    The p-value is the share of orderings of y whose |rho| is at least the
    observed one: exact over all n! orderings for n <= exact_max (3.6 million
    for ten languages, a few seconds), otherwise estimated from
    ``permutations`` random ones.
    """
    rho = spearman(x, y)
    n = len(x)
    if math.isnan(rho):
        return Estimate(rho)
    rx, ry = _ranks(x), _ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = math.sqrt((rx @ rx) * (ry @ ry))
    threshold = abs(rho) - 1e-9
    count = 0
    if n <= exact_max:
        orders = itertools.permutations(range(n))
        while chunk := list(itertools.islice(orders, 200_000)):
            count += int((np.abs(ry[np.array(chunk)] @ rx) / denominator >= threshold).sum())
        return Estimate(rho, p=count / math.factorial(n))
    rng = np.random.default_rng(seed)
    for start in range(0, permutations, 10_000):
        size = min(10_000, permutations - start)
        orders = np.argsort(rng.random((size, n)), axis=1)
        count += int((np.abs(ry[orders] @ rx) / denominator >= threshold).sum())
    return Estimate(rho, p=(count + 1) / (permutations + 1))


def holm(pvalues: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values, in the input order. None stays None."""
    present = [(p, i) for i, p in enumerate(pvalues) if p is not None]
    adjusted: list[float | None] = [None] * len(pvalues)
    running = 0.0
    for rank, (p, i) in enumerate(sorted(present)):
        running = max(running, min(1.0, (len(present) - rank) * p))
        adjusted[i] = running
    return adjusted


# --- command line ------------------------------------------------------------------

UNMASKED = "unmasked"
BASELINE_NAMES = (UNMASKED, "original")   # RQ3's original_translations.csv says "original"
CONTROL_SUFFIX = "_control"
POOLED = "all"


def masking_table(rows: Sequence[Mapping[str, str]], references: Mapping[str, str],
                  **kwargs) -> list[dict]:
    """RQ2's results table from translation rows.

    Each row has language, id, condition and translation. Condition
    "unmasked" (or "original", or none) is the baseline, so
    results/original_translations.csv can serve as it; a group's masked
    translations have the
    group's name as condition (shared, near_cognate, local_only) and its
    controls the name plus "_control". A sentence counts for a group when it
    has all three. ``references`` maps sentence ids to English references.
    Adds a pooled row over all languages, resampling sentence ids, and Holm
    adjusts the per-language effect p-values over all languages and groups.
    """
    table: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        condition = row.get("condition") or UNMASKED
        key = (row["language"], UNMASKED if condition in BASELINE_NAMES else condition)
        if row["id"] in table.setdefault(key, {}):
            raise ValueError(f"sentence {row['id']} appears twice in {key}")
        table[key][row["id"]] = row["translation"]
    languages = sorted({language for language, _ in table})
    groups = sorted({c for _, c in table if c != UNMASKED and not c.endswith(CONTROL_SUFFIX)})

    results, pooled = [], {}
    for group in groups:
        for language in languages:
            versions = [table.get((language, c), {}) for c in (UNMASKED, group, group + CONTROL_SUFFIX)]
            ids = sorted(set(versions[0]) & set(versions[1]) & set(versions[2]), key=_id_order)
            if not ids:
                continue
            for i in ids:
                pooled.setdefault(group, []).append((i, *(v[i] for v in versions)))
            results.append(_row(language, group, ids, [[v[i] for i in ids] for v in versions],
                                references, **kwargs))
    for row, p in zip(results, holm([r["effect p"] for r in results])):
        row["effect p, holm"] = p
    for group in groups:
        if group in pooled:
            ids = [i for i, *_ in pooled[group]]
            columns = [list(c) for c in zip(*[t[1:] for t in pooled[group]])]
            results.append(_row(POOLED, group, ids, columns, references, clusters=ids, **kwargs)
                           | {"effect p, holm": None})
    return results


def _id_order(i: str):
    return (0, int(i)) if i.isdigit() else (1, i)


def _row(language, group, ids, versions, references, **kwargs) -> dict:
    baseline, masked, control = versions
    m = masking_effect([references[i] for i in ids], baseline, masked, control, **kwargs)
    row = {"language": language, "group": group, "sentences": m.sentences,
           "baseline": m.baseline, "masked": m.masked, "control": m.control}
    for name, e in (("drop", m.drop), ("control drop", m.control_drop), ("effect", m.effect)):
        row |= {name: e.value, f"{name} low": e.low, f"{name} high": e.high}
    row["effect p"] = m.effect.p
    return row


def _read(paths: Sequence[Path]) -> list[dict]:
    rows = []
    for path in paths:
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def _fmt(v) -> str:
    return "" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def _masking_command(args) -> None:
    from neighbor.data import load_sentences

    references = {str(s.id): s.text["english"] for s in load_sentences() if "english" in s.text}
    results = masking_table(_read(args.files), references, resamples=args.resamples, seed=args.seed)
    if not results:
        raise SystemExit("no sentence has an unmasked, a masked and a control translation")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows({k: _fmt(v) for k, v in r.items()} for r in results)
    print("chrF++ drop when a group is masked, against its matched control (95% bootstrap intervals)")
    print(f"  {'group':13} {'language':12} {'n':>5} {'base':>6} {'drop':>22} {'control drop':>22} "
          f"{'effect':>22} {'p':>7} {'holm':>7}")
    for r in results:
        cells = [f"{r[k]:+6.2f} ({r[k + ' low']:+6.2f}, {r[k + ' high']:+6.2f})"
                 for k in ("drop", "control drop", "effect")]
        print(f"  {r['group']:13} {r['language']:12} {r['sentences']:>5} {r['baseline']:6.2f} "
              + " ".join(f"{c:>22}" for c in cells)
              + f" {r['effect p']:7.4f} {_fmt(r['effect p, holm']):>7}")


def _correlation_command(args) -> None:
    rows = _read([args.file])
    x = [float(r[args.x]) for r in rows]
    y = [float(r[args.y]) for r in rows]
    result = rank_correlation(x, y, seed=args.seed)
    how = "exact" if len(rows) <= EXACT_MAX else f"{PERMUTATIONS:,} random orderings"
    print(f"Spearman rho between {args.x} and {args.y} over {len(rows)} rows: "
          f"{result.value:+.3f}, two-sided permutation p = {result.p:.4f} ({how})")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    masking = commands.add_parser("masking", help="RQ2: chrF++ drops per masked group against controls")
    masking.add_argument("files", nargs="+", type=Path,
                         help="CSV files with language, id, translation and condition (default unmasked)")
    masking.add_argument("--out", type=Path, help="write the table as CSV")
    masking.add_argument("--resamples", type=int, default=RESAMPLES)
    masking.add_argument("--seed", type=int, default=SEED)
    masking.set_defaults(run=_masking_command)
    correlation = commands.add_parser("correlation", help="RQ1: Spearman rho with a permutation p-value")
    correlation.add_argument("file", type=Path, help="CSV with one row per language")
    correlation.add_argument("--x", required=True, help="column, e.g. closeness")
    correlation.add_argument("--y", required=True, help="column, e.g. peak_layer")
    correlation.add_argument("--seed", type=int, default=SEED)
    correlation.set_defaults(run=_correlation_command)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
