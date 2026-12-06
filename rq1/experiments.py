"""The RQ1 GPU runs. Each writes one CSV, appending one language at a time,
so an interrupted run resumes at the first language not yet saved.

- run_tracking: per-layer Indonesian and English probability and rank, for
  local -> English (the main experiment) or local -> Indonesian (the positive
  control, where English never appears in the prompt). With the learned lens's
  probabilities it gives the optional learned-lens run.
- run_similarity: cosine similarity of a local word's states to its
  Indonesian and English translations, and to an unrelated word's, per layer.

Every row records the model, the sampling seed and the lens, so files from
different models or runs cannot be mixed up.
"""

import csv
import json
import os
import random
import time

import numpy as np

from rq1 import FILES, LANG_NAMES, MODELS, N_WORDS, SAMPLE_SEED, SEED
from rq1.lens import cosine, track, word_states
from rq1.words import build_items, edit_distance, make_prompt, sample_run

TRACK_FIELDS = ["model", "lens", "target", "lang", "local", "ind", "eng", "n_eng_toks", "layer",
                "p_ind", "p_eng", "rank_ind", "rank_eng", "correct", "seed"]
SIMILARITY_FIELDS = ["model", "lang", "local", "ind", "eng", "other_ind", "edit_distance", "layer",
                     "sim_ind", "sim_eng_best", "sim_eng_first", "base_ind", "base_eng_best",
                     "base_eng_first", "seed"]


def items_for_model(usable_rows, senses, tokenizer):
    """Every language's filtered words, with this model's tokenizer."""
    return {lang: build_items(usable_rows, lang, senses, tokenizer) for lang in LANG_NAMES}


def done_languages(path):
    """Languages already saved in a results CSV."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["lang"] for row in csv.DictReader(f)}


def append_rows(path, rows, fields):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def run_tracking(probs_fn, items_by_lang, target, path, model_slug, lens="logit",
                 n_words=N_WORDS, seed=SAMPLE_SEED, languages=None):
    """Track both candidate words at every layer, for n_words words per language.

    probs_fn(prompt) gives the (layers + 1, vocab) probabilities. target is
    "english" (main experiment) or "indonesian" (positive control). A word is
    correct when the final layer's top token is a first token of the target:
    any English sense, or the Indonesian word.
    """
    done = done_languages(path)
    for lang in languages or LANG_NAMES:
        if lang in done:
            print(f"{lang}: already saved")
            continue
        start, rows = time.time(), []
        for item, examples in sample_run(items_by_lang[lang], n_words, seed):
            t = track(probs_fn(make_prompt(LANG_NAMES[lang], item, examples, target)),
                      item["ind_tok"], item["eng_toks"])
            correct = t["top"] in item["eng_toks"] if target == "english" else t["top"] == item["ind_tok"]
            for layer in range(len(t["p_ind"])):
                rows.append({"model": model_slug, "lens": lens, "target": target, "lang": lang,
                             "local": item["local"], "ind": item["ind"], "eng": "|".join(item["eng"]),
                             "n_eng_toks": len(item["eng_toks"]), "layer": layer,
                             "p_ind": float(t["p_ind"][layer]), "p_eng": float(t["p_eng"][layer]),
                             "rank_ind": int(t["rank_ind"][layer]), "rank_eng": int(t["rank_eng"][layer]),
                             "correct": correct, "seed": seed})
        append_rows(path, rows, TRACK_FIELDS)
        words = len({r["local"] for r in rows})
        accuracy = sum(r["correct"] for r in rows if r["layer"] == 0) / max(words, 1)
        print(f"{lang}: saved {words} words, accuracy {accuracy:.2f} ({time.time() - start:.0f} s)")


def run_similarity(model, tokenizer, items_by_lang, path, model_slug, n_words=N_WORDS,
                   seed=SAMPLE_SEED, languages=None):
    """Similarity of each local word to its translations and to an unrelated word, per layer.

    Uses the same words as run_tracking. English counts the best sense: the
    highest similarity over all of the word's English senses, taken per
    layer. The unrelated word (another word of the same language with a
    different Indonesian meaning) is scored the same way, so taking the best of
    several senses raises the baseline as much as the real comparison.
    sim_eng_first keeps the alphabetically first sense, as in the first run.
    """
    done = done_languages(path)
    for lang in languages or LANG_NAMES:
        if lang in done:
            print(f"{lang}: already saved")
            continue
        start, rows, cache = time.time(), [], {}
        pool = items_by_lang[lang]
        rng = random.Random(f"{seed}:{lang}:similarity")

        def states(word):
            if word not in cache:
                cache[word] = word_states(model, tokenizer, word)
            return cache[word]

        def best(local, senses):   # (best sense per layer, first sense)
            sims = np.stack([cosine(local, states(e)) for e in senses])
            return sims.max(axis=0), sims[0]

        for item, _ in sample_run(pool, n_words, seed):
            other = rng.choice([x for x in pool if x["ind"].lower() != item["ind"].lower()])
            local = states(item["local"])
            sim_ind, base_ind = cosine(local, states(item["ind"])), cosine(local, states(other["ind"]))
            sim_best, sim_first = best(local, item["eng"])
            base_best, base_first = best(local, other["eng"])
            distance = edit_distance(item["local"], item["ind"])
            for layer in range(len(sim_ind)):
                rows.append({"model": model_slug, "lang": lang, "local": item["local"], "ind": item["ind"],
                             "eng": "|".join(item["eng"]), "other_ind": other["ind"],
                             "edit_distance": round(distance, 4), "layer": layer,
                             "sim_ind": float(sim_ind[layer]), "sim_eng_best": float(sim_best[layer]),
                             "sim_eng_first": float(sim_first[layer]), "base_ind": float(base_ind[layer]),
                             "base_eng_best": float(base_best[layer]),
                             "base_eng_first": float(base_first[layer]), "seed": seed})
        append_rows(path, rows, SIMILARITY_FIELDS)
        print(f"{lang}: saved {len(rows) // len(sim_ind)} words ({time.time() - start:.0f} s)")


def lens_texts(mt_rows, n_per_language, seed=SEED):
    """NusaX MT sentences for fitting a learned lens: n per language, all ten local
    languages plus Indonesian and English. RQ1's prompts are lexicon words, so no
    sentence is an experiment prompt."""
    columns = [name.lower().replace(" ", "_") for name in LANG_NAMES.values()] + ["indonesian", "english"]
    rng = random.Random(seed)
    texts = []
    for column in columns:
        cells = [row[column].strip() for row in mt_rows if row.get(column, "").strip()]
        texts += rng.sample(cells, min(n_per_language, len(cells)))
    return texts


def write_info(out_dir, key, model, tokenizer, parts, **extra):
    """Record what produced a model's results: run_info.json in its folder."""
    import torch
    import transformers

    info = {"model": MODELS[key]["id"], "slug": MODELS[key]["slug"],
            "revision_requested": MODELS[key]["revision"],
            "commit": getattr(model.config, "_commit_hash", None), "dtype": "bfloat16",
            "layers": parts["n_layers"], "hidden_size": parts["hidden_size"], "vocab": parts["vocab"],
            "final_norm": parts["norm_name"], "softcap": parts["softcap"],
            "sample_seed": SAMPLE_SEED, "bootstrap_seed": SEED, "words_per_language": N_WORDS,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__, "date": time.strftime("%Y-%m-%d %H:%M"), **extra}
    with open(os.path.join(out_dir, FILES["info"]), "w") as f:
        json.dump(info, f, indent=2)
    return info
