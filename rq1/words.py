"""Lexicon items for RQ1: the word filters, sampling and few-shot prompts.

A word is kept when (1) its Indonesian headword has a single-word English
translation, (2) the Indonesian word's first token differs from the first
token of every English sense, and (3) the local word's first token differs
from the Indonesian one. Duplicate local words are skipped. The filters use
the tokenizer of the model under study, so each model has its own word list.

Few-shot examples never share the query's Indonesian meaning, so the answer
cannot leak into the prompt.
"""

import csv
import random

from rq1 import N_SHOT, SAMPLE_SEED


def read_csv(path):
    """Rows of a CSV as dicts, read as plain strings ("nan" and "na" are real words)."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def english_senses(english_rows):
    """Indonesian headword (lowercase) -> set of its single-word English senses."""
    senses = {}
    for row in english_rows:
        ind, eng = row["indonesian"].lower().strip(), row["english"].lower().strip()
        if ind and eng and len(eng.split()) == 1:
            senses.setdefault(ind, set()).add(eng)
    return senses


def first_token(tokenizer, word):
    ids = tokenizer(word, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None


def build_items(usable_rows, lang, senses, tokenizer):
    """The filtered words of one language, in usable_words.csv order."""
    items, seen = [], set()
    for row in usable_rows:
        if row["lang"] != lang:
            continue
        local, ind = row["local"].strip(), row["indonesian"].strip()
        eng = sorted(senses.get(ind.lower(), []))
        if local.lower() in seen or not eng:
            continue
        ind_tok, local_tok = first_token(tokenizer, ind), first_token(tokenizer, local)
        eng_toks = sorted({first_token(tokenizer, e) for e in eng} - {None})
        if ind_tok is None or ind_tok in eng_toks or local_tok == ind_tok:
            continue
        seen.add(local.lower())
        items.append({"local": local, "ind": ind, "eng": eng, "ind_tok": ind_tok, "eng_toks": eng_toks})
    return items


def examples_for(item, pool, rng, n_shot=N_SHOT):
    """n_shot examples from the pool that never share the item's Indonesian meaning."""
    candidates = [x for x in pool if x["ind"].lower() != item["ind"].lower()]
    return rng.sample(candidates, n_shot)


def sample_run(pool, n_words, seed=SAMPLE_SEED, n_shot=N_SHOT):
    """[(item, examples)] for one language: n_words items, each with its examples.

    Draws in the same order as the first Gemma run (random.seed(0), sample the
    words, then each word's examples in turn), so it reproduces those prompts.
    """
    rng = random.Random(seed)
    sample = rng.sample(pool, min(n_words, len(pool)))
    return [(item, examples_for(item, pool, rng, n_shot)) for item in sample]


def make_prompt(label, query, examples, target="english"):
    """Five example pairs, then the query with its answer left open after a quote.

    target="english": local -> English, the examples show the first English
    sense (as in the first Gemma run). target="indonesian": local ->
    Indonesian, the positive control; English never appears in the prompt.
    """
    if target == "english":
        lines = [f'{label}: "{ex["local"]}" - English: "{ex["eng"][0]}"' for ex in examples]
        lines.append(f'{label}: "{query["local"]}" - English: "')
    elif target == "indonesian":
        lines = [f'{label}: "{ex["local"]}" - Indonesian: "{ex["ind"]}"' for ex in examples]
        lines.append(f'{label}: "{query["local"]}" - Indonesian: "')
    else:
        raise ValueError(f"unknown target {target!r}")
    return "\n".join(lines)


def edit_distance(a, b):
    """Levenshtein distance divided by the longer length: 0 same, 1 nothing shared."""
    a, b = a.lower(), b.lower()
    if not a and not b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1] / max(len(a), len(b))
