"""Reading the layers the logit lens cannot decode (optional, the notebooks' last cell).

Three readers, each run on the same words, prompts and seed as the main
experiment, each saved to its own CSV (resumable per language). Nothing else
in the package uses this module.

- Patchscope (Ghandeharioun et al., 2024): the local word's hidden state at
  layer l is pasted over a placeholder in a neutral repeat-the-word prompt,
  and the model's own next token says what the state encodes: the local form,
  the Indonesian word, the English word or something else. The prompt holds
  only numbers and symbols, so it does not hint at either language.
- Causal patching: in the main local -> English prompt, the local word's state
  at layer l is replaced by the state of its Indonesian translation, its
  English translation, or an unrelated Indonesian or English word (each taken
  from the same prompt with that word as the query). How much of the English
  answer's probability survives shows which substitutes the model can use at
  that layer. Caveat: an English substitute can be copied to the output
  rather than translated, so compare each translation with its own unrelated
  control, not the two translations directly.
- Retrieval: at each layer, the rank of the word's own Indonesian translation
  among all the language's sampled Indonesian words by cosine similarity, and
  likewise for English (best sense). No training and no target hint.

Patching replaces hidden_states[l] (the output of decoder layer l - 1) at one
position, for 1 <= l < n_layers. check_patching() confirms the indexing: a
state pasted back into its own prompt must leave the logits unchanged.
Gemma 4 also feeds each layer a per-layer embedding of the input token, so a
patched position keeps the placeholder's per-layer embedding; Qwen has none,
which makes it the cleaner reading.
"""

import random
import time

import numpy as np

from rq1 import LANG_NAMES, N_WORDS, SAMPLE_SEED
from rq1.experiments import append_rows, done_languages
from rq1.lens import cosine, word_states
from rq1.words import first_token, make_prompt, sample_run

# Numbers and symbols only, so the read-out is not primed toward either language.
# The answer follows a quote, as in the experiment prompts, so first tokens match.
INSPECT_PROMPT = '"1135" -> "1135"\n"qz" -> "qz"\n"@#" -> "@#"\n"x" -> "'
PATCH_CONDITIONS = ("indonesian", "english", "unrelated_indonesian", "unrelated_english")
PATCH_WORDS = 40        # correctly translated words per language for causal patching (it is the slow one)

PATCHSCOPE_FIELDS = ["model", "lang", "local", "ind", "eng", "layer", "p_local", "p_ind", "p_eng",
                     "rank_local", "rank_ind", "rank_eng", "top", "decoded_as", "seed"]
PATCHING_FIELDS = ["model", "lang", "local", "ind", "eng", "condition", "substitute", "layer",
                   "p_eng_clean", "p_eng_patched", "retained", "still_correct", "seed"]
RETRIEVAL_FIELDS = ["model", "lang", "local", "ind", "eng", "layer", "rank_ind", "rank_eng",
                    "candidates_ind", "candidates_eng", "seed"]


# --- patching machinery -------------------------------------------------------------------

def decoder_layers(model, parts):
    """The model's list of decoder layers, next to its final norm."""
    return model.get_submodule(parts["norm_name"].rsplit(".", 1)[0] + ".layers")


def token_index(tokenizer, text, char_end):
    """Index of the token that holds the character just before char_end."""
    offsets = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    for i, (start, end) in enumerate(offsets):
        if start < char_end <= end:
            return i
    raise ValueError(f"no token ends near character {char_end} of {text!r}")


def states_at(model, tokenizer, text, position):
    """hidden_states[l][position] for every l: (layers + 1, hidden)."""
    import torch

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        states = model(**inputs, output_hidden_states=True).hidden_states
    return torch.stack([h[0, position] for h in states])


def patched_logits(model, tokenizer, parts, text, position, layer, state):
    """Last-position logits with hidden_states[layer][position] replaced by state."""
    import torch

    if not 1 <= layer < parts["n_layers"]:
        raise ValueError("patch layers 1 .. n_layers - 1")

    def hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        h[0, position] = state.to(h.dtype)
        return output

    handle = decoder_layers(model, parts)[layer - 1].register_forward_hook(hook)
    try:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            return model(**inputs).logits[0, -1].float()
    finally:
        handle.remove()


def clean_logits(model, tokenizer, text):
    import torch

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        return model(**inputs).logits[0, -1].float()


def check_patching(model, tokenizer, parts, text="The capital of France is Paris", position=2):
    """Assert that pasting a prompt's own state back changes nothing, at every layer; return the gap."""
    states = states_at(model, tokenizer, text, position)
    clean = clean_logits(model, tokenizer, text)
    gap = max(float((patched_logits(model, tokenizer, parts, text, position, layer, states[layer]) - clean)
                    .abs().max()) for layer in range(1, parts["n_layers"]))
    assert gap < 0.5, f"patching its own state changed the logits by {gap:.3f}: layer indexing is off"
    return gap


def query_end(prompt, word):
    """Character index just after the query word (the last quoted word of a prompt)."""
    return prompt.rindex(f'"{word}"') + 1 + len(word)


def _rank(probs, p):
    return int((probs > p).sum()) + 1


# --- 1. Patchscope --------------------------------------------------------------------------

def run_patchscope(model, tokenizer, parts, items_by_lang, path, model_slug, n_words=N_WORDS,
                   seed=SAMPLE_SEED, languages=None, prompt=INSPECT_PROMPT):
    """What the model reads out of the local word's state at each layer."""
    import torch

    target_position = token_index(tokenizer, prompt, prompt.rindex('"x"') + 2)
    done = done_languages(path)
    for lang in languages or LANG_NAMES:
        if lang in done:
            print(f"{lang}: already saved")
            continue
        start, rows = time.time(), []
        for item, _ in sample_run(items_by_lang[lang], n_words, seed):
            text = f'Word: "{item["local"]}'
            source = states_at(model, tokenizer, text, token_index(tokenizer, text, len(text)))
            local_tok = first_token(tokenizer, item["local"])
            for layer in range(1, parts["n_layers"]):
                probs = torch.softmax(patched_logits(model, tokenizer, parts, prompt, target_position, layer,
                                                     source[layer]), dim=-1)
                p_local, p_ind = probs[local_tok], probs[item["ind_tok"]]
                p_eng = probs[item["eng_toks"]]
                top = int(probs.argmax())
                decoded = ("indonesian" if top == item["ind_tok"] else "english" if top in item["eng_toks"]
                           else "local" if top == local_tok else "other")
                rows.append({"model": model_slug, "lang": lang, "local": item["local"], "ind": item["ind"],
                             "eng": "|".join(item["eng"]), "layer": layer, "p_local": float(p_local),
                             "p_ind": float(p_ind), "p_eng": float(p_eng.sum()),
                             "rank_local": _rank(probs, p_local), "rank_ind": _rank(probs, p_ind),
                             "rank_eng": _rank(probs, p_eng.max()), "top": tokenizer.decode([top]),
                             "decoded_as": decoded, "seed": seed})
        append_rows(path, rows, PATCHSCOPE_FIELDS)
        print(f"{lang}: saved {len({r['local'] for r in rows})} words ({time.time() - start:.0f} s)")


# --- 2. Causal patching ------------------------------------------------------------------------

def run_patching(model, tokenizer, parts, items_by_lang, path, model_slug, n_words=N_WORDS,
                 max_correct=PATCH_WORDS, seed=SAMPLE_SEED, languages=None, conditions=PATCH_CONDITIONS,
                 layer_step=1):
    """How much of the English answer survives when the local word's state is swapped at layer l.

    Uses the main experiment's prompts, keeping the first max_correct words the
    model translates correctly (the others have no answer to preserve).
    """
    import torch

    done = done_languages(path)
    for lang in languages or LANG_NAMES:
        if lang in done:
            print(f"{lang}: already saved")
            continue
        start, rows, kept = time.time(), [], 0
        pool = items_by_lang[lang]
        rng = random.Random(f"{seed}:{lang}:patching")
        for item, examples in sample_run(pool, n_words, seed):
            if kept >= max_correct:
                break
            label = LANG_NAMES[lang]
            prompt = make_prompt(label, item, examples, "english")
            clean = torch.softmax(clean_logits(model, tokenizer, prompt), dim=-1)
            top = int(clean.argmax())
            if top not in item["eng_toks"]:
                continue
            kept += 1
            p_clean = float(clean[item["eng_toks"]].sum())
            position = token_index(tokenizer, prompt, query_end(prompt, item["local"]))
            other = rng.choice([x for x in pool if x["ind"].lower() != item["ind"].lower()])
            answer = next((e for e in item["eng"] if first_token(tokenizer, e) == top), item["eng"][0])
            substitutes = {"indonesian": item["ind"], "english": answer,
                           "unrelated_indonesian": other["ind"], "unrelated_english": other["eng"][0]}
            for condition in conditions:
                word = substitutes[condition]
                sub_prompt = make_prompt(label, {**item, "local": word}, examples, "english")
                source = states_at(model, tokenizer, sub_prompt,
                                   token_index(tokenizer, sub_prompt, query_end(sub_prompt, word)))
                for layer in range(1, parts["n_layers"], layer_step):
                    probs = torch.softmax(patched_logits(model, tokenizer, parts, prompt, position, layer,
                                                         source[layer]), dim=-1)
                    p = float(probs[item["eng_toks"]].sum())
                    rows.append({"model": model_slug, "lang": lang, "local": item["local"], "ind": item["ind"],
                                 "eng": "|".join(item["eng"]), "condition": condition, "substitute": word,
                                 "layer": layer, "p_eng_clean": p_clean, "p_eng_patched": p,
                                 "retained": p / p_clean, "still_correct": int(probs.argmax()) in item["eng_toks"],
                                 "seed": seed})
        append_rows(path, rows, PATCHING_FIELDS)
        print(f"{lang}: saved {kept} correctly translated words ({time.time() - start:.0f} s)")


# --- 3. Retrieval -------------------------------------------------------------------------------

def run_retrieval(model, tokenizer, items_by_lang, path, model_slug, n_words=N_WORDS, seed=SAMPLE_SEED,
                  languages=None):
    """Per layer, the rank of each word's own translation among the language's sampled words.

    Candidates sharing the word's Indonesian meaning count as correct, so a
    word's rank is 1 + the candidates of other meanings that are more similar.
    An English candidate scores its best sense, as in the similarity test.
    """
    done = done_languages(path)
    for lang in languages or LANG_NAMES:
        if lang in done:
            print(f"{lang}: already saved")
            continue
        start, cache = time.time(), {}

        def states(word):
            if word not in cache:
                cache[word] = word_states(model, tokenizer, word)
            return cache[word]

        sample = [item for item, _ in sample_run(items_by_lang[lang], n_words, seed)]
        meanings = np.array([item["ind"].lower() for item in sample])
        rows = []
        for i, item in enumerate(sample):
            local = states(item["local"])
            sim_ind = np.stack([cosine(local, states(c["ind"])) for c in sample])            # (words, layers+1)
            sim_eng = np.stack([np.max([cosine(local, states(e)) for e in c["eng"]], axis=0) for c in sample])
            other = meanings != meanings[i]
            for layer in range(sim_ind.shape[1]):
                rows.append({"model": model_slug, "lang": lang, "local": item["local"], "ind": item["ind"],
                             "eng": "|".join(item["eng"]), "layer": layer,
                             "rank_ind": 1 + int((sim_ind[other, layer] > sim_ind[i, layer]).sum()),
                             "rank_eng": 1 + int((sim_eng[other, layer] > sim_eng[i, layer]).sum()),
                             "candidates_ind": int(other.sum()) + 1, "candidates_eng": int(other.sum()) + 1,
                             "seed": seed})
        append_rows(path, rows, RETRIEVAL_FIELDS)
        print(f"{lang}: saved {len(sample)} words ({time.time() - start:.0f} s)")


# --- summaries (no GPU) ---------------------------------------------------------------------------

def summarize(patchscope=None, patching=None, retrieval=None):
    """Per-layer tables over all languages: {name: DataFrame}. Inputs are the saved CSVs as DataFrames."""
    import pandas as pd

    out = {}
    if patchscope is not None:
        shares = pd.crosstab(patchscope["layer"], patchscope["decoded_as"], normalize="index")
        out["patchscope"] = shares.join(patchscope.groupby("layer")[["p_local", "p_ind", "p_eng"]].mean())
    if patching is not None:
        out["patching"] = patching.pivot_table(index="layer", columns="condition",
                                               values=["retained", "still_correct"], aggfunc="mean")
    if retrieval is not None:
        r = retrieval.assign(top1_ind=retrieval["rank_ind"] == 1, top1_eng=retrieval["rank_eng"] == 1)
        out["retrieval"] = r.groupby("layer")[["top1_ind", "top1_eng", "rank_ind", "rank_eng"]].agg(
            {"top1_ind": "mean", "top1_eng": "mean", "rank_ind": "median", "rank_eng": "median"})
    return out
