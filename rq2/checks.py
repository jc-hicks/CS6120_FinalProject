"""Robustness checks and cross-language correlations behind RQ2's results.

Run from the repo root after rq2.translate and the baselines exist:

    python3 -m rq2.checks

Writes results/rq2/checks.csv with three kinds of rows:

- ``copy``: the share of translations that copy the ``___`` placeholder, per
  condition.
- ``effect``: the pooled effect of each group (control drop minus masked
  drop, as in neighbor.stats) under each check:
    all           every pair, as in results/rq2/masking.csv
    copies deleted  placeholders removed from every translation
    no copies     only pairs where neither translation copies the placeholder
    no verbatim   only pairs where neither masked word appears verbatim in the
                  unmasked translation (loanwords, names that pass through)
    few shared / many shared  shared group only, sentences with at most two
                  or at least three shared words
- ``correlation``: Spearman's rho over the ten languages between a group's
  effect and the language's unmasked chrF++ or its closeness (word share,
  eda/tables/summary.csv), with exact permutation p-values; for all pairs
  and for "no verbatim".
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

from eda.constants import LANGS
from neighbor.data import load_sentences
from neighbor.stats import CONTROL_SUFFIX, POOLED, masking_table, rank_correlation
from neighbor.words import GROUPS, SHARED, label_sentence
from rq2.translate import BASELINES, OUT as MASKED

OUT = Path("results/rq2/checks.csv")
CLOSENESS = Path("eda/tables/summary.csv")
COPY = re.compile(r"_{2,}")
FEW_SHARED = 2
FIELDS = ["kind", "check", "group", "against", "sentences", "value", "low", "high", "p"]


def copies(translation: str) -> bool:
    return bool(COPY.search(translation))


def delete_copies(translation: str) -> str:
    text = COPY.sub(" ", translation)
    return re.sub(r"\s+([.,!?;:])", r"\1", re.sub(r"\s+", " ", text)).strip()


def verbatim(word: str, translation: str) -> bool:
    return bool(re.search(r"\b" + re.escape(word.lower()) + r"\b", translation.lower()))


def keep_pairs(rows: list[dict], keep) -> list[dict]:
    """Rows of the (masked, control) pairs for which ``keep(masked, control)`` holds."""
    by = {(r["language"], r["id"], r["condition"]): r for r in rows}
    kept = []
    for (language, i, condition), masked in by.items():
        if condition in GROUPS:
            control = by[(language, i, condition + CONTROL_SUFFIX)]
            if keep(masked, control):
                kept += [masked, control]
    return kept


def shared_counts(languages: set[str]) -> dict[tuple[str, str], int]:
    counts = {}
    for language in languages:
        for s in load_sentences("test", languages=(language, "indonesian", "english")):
            words = label_sentence(s.text[language], s.text["indonesian"], s.text.get("english"))
            counts[language, str(s.id)] = sum(w.label == SHARED for w in words)
    return counts


def checks(masked: list[dict], baseline: list[dict]) -> dict[str, list[dict]]:
    """The masked rows each check keeps (or changes)."""
    unmasked = {(r["language"], r["id"]): r["translation"] for r in baseline}
    shared = shared_counts({r["language"] for r in masked})
    in_group = lambda group: [r for r in masked if r["condition"] in (group, group + CONTROL_SUFFIX)]
    return {
        "all": masked,
        "copies deleted": [{**r, "translation": delete_copies(r["translation"])} for r in masked],
        "no copies": keep_pairs(masked, lambda m, c: not copies(m["translation"]) and not copies(c["translation"])),
        "no verbatim": keep_pairs(masked, lambda m, c: not any(
            verbatim(r["word"], unmasked[r["language"], r["id"]]) for r in (m, c))),
        "few shared": [r for r in in_group(SHARED) if shared[r["language"], r["id"]] <= FEW_SHARED],
        "many shared": [r for r in in_group(SHARED) if shared[r["language"], r["id"]] > FEW_SHARED],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--masked", type=Path, default=MASKED)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args()

    with open(args.masked, newline="") as f:
        masked = list(csv.DictReader(f))
    baseline = []
    for path in BASELINES:
        with open(path, newline="") as f:
            baseline += list(csv.DictReader(f))
    references = {str(s.id): s.text["english"] for s in load_sentences() if "english" in s.text}
    with open(CLOSENESS, newline="") as f:
        closeness = {LANGS[r["lang"]]: float(r["word_share"]) for r in csv.DictReader(f)}

    out = []
    totals = defaultdict(lambda: [0, 0])
    for r in masked:
        totals[r["condition"]][0] += copies(r["translation"])
        totals[r["condition"]][1] += 1
    totals["all"] = [sum(t[0] for t in totals.values()), sum(t[1] for t in totals.values())]
    for condition, (k, n) in totals.items():
        out.append({"kind": "copy", "check": "all", "group": condition, "sentences": n, "value": k / n})

    for check, rows in checks(masked, baseline).items():
        table = masking_table(baseline + rows, references, resamples=args.resamples)
        for r in table:
            if r["language"] == POOLED:
                out.append({"kind": "effect", "check": check, "group": r["group"], "sentences": r["sentences"],
                            "value": r["effect"], "low": r["effect low"], "high": r["effect high"],
                            "p": r["effect p"]})
        if check in ("all", "no verbatim"):
            for group in GROUPS:
                per = [r for r in table if r["group"] == group and r["language"] != POOLED]
                for against, x in (("baseline", [r["baseline"] for r in per]),
                                   ("closeness", [closeness[r["language"]] for r in per])):
                    rho = rank_correlation(x, [r["effect"] for r in per])
                    out.append({"kind": "correlation", "check": check, "group": group, "against": against,
                                "sentences": len(per), "value": rho.value, "p": rho.p})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in out:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    for r in out:
        value = f"{r['value']:+.3f}" if r["kind"] != "copy" else f"{r['value']:.3f}"
        interval = f" ({r['low']:+.2f}, {r['high']:+.2f})" if "low" in r else ""
        p = f"  p={r['p']:.4f}" if r.get("p") is not None else ""
        print(f"{r['kind']:12} {r['check']:15} {r['group']:22} {r.get('against', ''):10} "
              f"n={r['sentences']:<5} {value}{interval}{p}")


if __name__ == "__main__":
    main()
