"""Write the RQ1 notebooks from one cell list: python -m rq1.build_notebooks

- rq1/rq1_followup_cluster.ipynb: for the Explorer cluster. Same folder mapping
  as rq1_explorer_v2.ipynb (data in /home/<user>/nlp_rq1, model cache in
  /scratch/<user>/hf_cache, results in /home/<user>/nlp_rq1/results/<model>/).
  The cluster folder has no repo, so this notebook carries its own copy of the
  rq1 modules and of the neighbor.stats functions it uses, pasted in here.
- rq1/rq1_followup_local.ipynb: the same cells, reading the repo and importing
  the rq1 package; analysis-only without a 20+ GB GPU.
- rq1/rq1_local.ipynb: the local version of rq1_explorer_v2.ipynb (Task 1).

Edit the modules or the cells below, never the generated notebooks, then rerun
this script.
"""

import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RQ1 = ROOT / "rq1"
INLINED = ("__init__", "words", "lens", "experiments", "analysis")   # dependency order
STATS_NAMES = ("SEED", "RESAMPLES", "LEVEL", "EXACT_MAX", "PERMUTATIONS", "Estimate", "_resampler",
               "_summarize", "bootstrap", "_ranks", "spearman", "rank_correlation", "holm")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def notebook(cells):
    return {"cells": [{**c, "source": c["source"].splitlines(keepends=True)} for c in cells],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def module_source(name):
    """A module's code without its imports of rq1 and neighbor.stats (inlined alongside)."""
    text = (RQ1 / f"{name}.py").read_text(encoding="utf-8")
    kept = [line for line in text.splitlines()
            if not re.match(r"\s*(from rq1(\.\w+)? import|import rq1|from neighbor\.stats import)", line)]
    text = "\n".join(kept)
    assert "rq1." not in re.sub(r'"""[\s\S]*?"""|#.*', "", text).replace("rq1.analysis.run_all", ""), name
    return f"# ---- rq1/{name}.py " + "-" * 40 + "\n" + text.strip() + "\n"


def stats_source():
    """The neighbor.stats functions the analysis uses, copied unchanged (James's code)."""
    text = (ROOT / "neighbor" / "stats.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    parts = []
    for node in tree.body:
        names = ([t.id for t in node.targets if isinstance(t, ast.Name)] if isinstance(node, ast.Assign)
                 else [node.name] if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else [])
        if any(n in STATS_NAMES for n in names):
            segment = ast.get_source_segment(text, node)
            decorators = "".join(f"@{ast.get_source_segment(text, d)}\n" for d in getattr(node, "decorator_list", []))
            parts.append(decorators + segment)
    header = ("# ---- copied from neighbor/stats.py (do not edit here) " + "-" * 20 + "\n"
              "import itertools\nimport math\nfrom dataclasses import dataclass\n"
              "from typing import Callable, Hashable, Mapping, Sequence\n\nimport numpy as np\n\n")
    return header + "\n\n".join(parts) + "\n\nSTATS_SEED = SEED\n"


# --- the follow-up notebook -----------------------------------------------------------------

INTRO = """
# RQ1 follow-up: {where}

Everything still to do for RQ1, for one model at a time (set `MODEL_KEY` in Cell 1):
**Gemma 4 E4B first, then the robustness model Qwen2.5-7B.** Every result is a CSV in
the model's folder, with the model name and the sampling seed in each row, and
`run_info.json` records the model commit, layers, final norm, soft-capping and versions.
Each run saves one language at a time, so rerunning a cell resumes where it stopped.

{paths}

**Cells:** 1 setup, 2 shared code, 3 load the model and check the lens, 4 words and sanity
checks (stop here if they look broken), 5 (a) main experiment, 6 (b) positive control,
7 (d) representation similarity, 8 (c, e) rank view, summary table and correlations,
9 (g) optional learned lens. The French noise floor of the proposal is replaced by the
unrelated-word baseline in Cell 7.
"""

CLUSTER_PATHS = """
**Session:** Open OnDemand → JupyterLab, GPU partition, **A100**, 4 CPUs, **32 GB memory**, a CUDA 12 module.

**Where things live** (the same mapping as `rq1_explorer_v2.ipynb`)
- Data: `/home/<user>/nlp_rq1/` with `lexicon/`, `usable_words.csv`, `summary.csv`.
  For the optional learned lens, also copy the repo's `data/nusax/mt/` there as `nlp_rq1/mt/`.
- Model cache: `/scratch/<user>/hf_cache` (Gemma ~16 GB, Qwen ~15 GB)
- Results: `/home/<user>/nlp_rq1/results/<model>/` (`gemma-4-E4B/`, `qwen2.5-7b/`). The first
  run's `nlp_rq1/results/rq1_layer_probs.csv` stays where it is and is only compared against.

**Afterwards:** copy each `nlp_rq1/results/<model>/` folder into the repo as
`results/rq1/<model>/`, then run `python -m rq1.figure` in the repo.

**Order:** Cell 0 once per account (then restart the kernel). Always start with Cell 1 in a
freshly restarted kernel.
"""

LOCAL_PATHS = """
**Paths:** data from the repo (`eda/tables/`, `data/nusax/`), results in `results/rq1/<model>/`.
Start the kernel from the repo root (or from `rq1/`; Cell 1 finds the root).

**No 20+ GB GPU here?** Then this notebook runs in **analysis-only mode**: it never loads the
models at reduced precision (4-bit damaged Gemma, 8-bit was very slow), skips Cells 3-7 and 9,
and Cell 8 analyzes whatever results are already saved (copied from the cluster).
"""

PIP = """
!pip install -q --user -U transformers accelerate filelock
# The "dependency resolver" warnings about datasets / fastembed / sentence-transformers are safe to ignore.
"""

CLUSTER_SETUP = """
MODEL_KEY = "gemma"      # "gemma" (Gemma 4 E4B) or "qwen" (Qwen2.5-7B, the robustness model)

import os
SCRATCH = f"/scratch/{os.environ['USER']}"
os.environ["HF_HOME"] = f"{SCRATCH}/hf_cache"      # must be set BEFORE importing transformers
CACHE_DIR = os.environ["HF_HOME"]
os.makedirs(CACHE_DIR, exist_ok=True)

DATA_DIR = f"/home/{os.environ['USER']}/nlp_rq1"
USABLE_CSV = f"{DATA_DIR}/usable_words.csv"
SUMMARY_CSV = f"{DATA_DIR}/summary.csv"
ENGLISH_CSV = f"{DATA_DIR}/lexicon/english.csv"
MT_DIR = f"{DATA_DIR}/mt"                            # only for the optional learned lens
LEGACY_MAIN = f"{DATA_DIR}/results/rq1_layer_probs.csv"
RESULTS_ROOT = f"{DATA_DIR}/results"
print("HF_HOME:", CACHE_DIR, "| data:", DATA_DIR, os.listdir(DATA_DIR))
"""

LOCAL_SETUP = """
MODEL_KEY = "gemma"      # "gemma" (Gemma 4 E4B) or "qwen" (Qwen2.5-7B, the robustness model)

import os, sys
ROOT = os.getcwd() if os.path.isdir("rq1") else os.path.dirname(os.getcwd())
assert os.path.isdir(os.path.join(ROOT, "rq1")), "Start the kernel from the repo root or from rq1/"
os.chdir(ROOT)
sys.path.insert(0, ROOT)
CACHE_DIR = None                                     # the default Hugging Face cache

USABLE_CSV = "eda/tables/usable_words.csv"
SUMMARY_CSV = "eda/tables/summary.csv"
ENGLISH_CSV = "data/nusax/lexicon/english.csv"
MT_DIR = "data/nusax/mt"
LEGACY_MAIN = "results/rq1/gemma-4-E4B/rq1_layer_probs.csv"
RESULTS_ROOT = "results/rq1"
print("Repo:", ROOT)
"""

LOCAL_IMPORTS = """
# The shared RQ1 code (the cluster notebook carries a pasted copy of the same modules).
import pandas as pd
from rq1 import FILES, LANG_NAMES, MODELS, N_WORDS, SAMPLE_SEED, SEED
from rq1.words import read_csv, english_senses, make_prompt, sample_run
from rq1.lens import (gpu_status, load_model, lens_parts, check_lens, layer_probs, generate, top_tokens,
                      ridge_accumulate, ridge_solve, learned_layer_probs, lens_agreement)
from rq1.experiments import items_for_model, run_tracking, run_similarity, lens_texts, write_info
from rq1.analysis import run_all, compare_with_first_run, read, middle_layers
"""

LOAD = """
SLUG = MODELS[MODEL_KEY]["slug"]
OUT_DIR = os.path.join(RESULTS_ROOT, SLUG)
os.makedirs(OUT_DIR, exist_ok=True)
PATHS = {name: os.path.join(OUT_DIR, f) for name, f in FILES.items()}

GPU_OK, GPU_GB, message = gpu_status()
print(message)
MODEL_READY = False
if GPU_OK:
    model, tokenizer = load_model(MODEL_KEY, cache_dir=CACHE_DIR)   # bf16 only, never 4/8-bit
    parts = lens_parts(model)
    gap = check_lens(model, tokenizer, parts)                        # lens on the last state = model logits
    info = write_info(OUT_DIR, MODEL_KEY, model, tokenizer, parts, lens_check_max_gap=gap)
    MODEL_READY = True
    print(f"Loaded {MODELS[MODEL_KEY]['id']} | layers {parts['n_layers']} | final norm {parts['norm_name']} "
          f"| softcap {parts['softcap']} | lens check gap {gap:.4f} | commit {info['commit']}")
else:
    print(f"Analysis-only mode: Cells 3-7 and 9 are skipped; Cell 8 reads {OUT_DIR}")
SKIP = "Skipped: no model loaded (analysis-only mode)."
"""

WORDS = """
# The filters use this model's tokenizer, so each model has its own word list.
usable, english = read_csv(USABLE_CSV), read_csv(ENGLISH_CSV)
if MODEL_READY:
    items_by_lang = items_for_model(usable, english_senses(english), tokenizer)
    print({lang: len(items) for lang, items in items_by_lang.items()})

    print("1:", repr(generate(model, tokenizer, "The capital of France is")))
    print("2:", repr(generate(model, tokenizer, 'French: "chat" - English: "cat"\\nFrench: "chien" - English: "dog"\\nFrench: "maison" - English: "')))
    print("3:", repr(generate(model, tokenizer, 'Indonesian: "rumah" - English: "house"\\nIndonesian: "anjing" - English: "dog"\\nIndonesian: "kucing" - English: "')))
    # Twelve Indonesian words: the top-5 should be sensible English words, not junk like "te".
    for item, examples in sample_run(items_by_lang["ban"], 12, seed=1):
        query = {**item, "local": item["ind"]}
        shots = [{**ex, "local": ex["ind"]} for ex in examples]
        top = top_tokens(model, tokenizer, make_prompt("Indonesian", query, shots))
        print(f'{item["ind"]:>14} | expected {item["eng"][:4]} | top-5 {[tokenizer.decode([t]) for t in top]}')
else:
    print(SKIP)
"""

MAIN = """
# (a) Main experiment: local -> English, all 10 languages, N_WORDS words each (same prompts as the first run).
if MODEL_READY:
    probs_fn = lambda prompt: layer_probs(model, tokenizer, parts, prompt)
    run_tracking(probs_fn, items_by_lang, "english", PATHS["main"], SLUG)
    if MODEL_KEY == "gemma":
        print("Against the first run (rq1_explorer_v2.ipynb):", compare_with_first_run(LEGACY_MAIN, PATHS["main"]))
else:
    print(SKIP)
"""

CONTROL = """
# (b) Positive control: local -> Indonesian; English never appears in the prompt. Same words as (a).
if MODEL_READY:
    run_tracking(probs_fn, items_by_lang, "indonesian", PATHS["control"], SLUG)
else:
    print(SKIP)
"""

SIMILARITY = """
# (d) Representation similarity, all 10 languages, the same words as (a): best English sense,
# minus an unrelated-word baseline (this replaces the proposal's French noise floor).
# The spelling control and bootstrap intervals are computed in Cell 8.
if MODEL_READY:
    run_similarity(model, tokenizer, items_by_lang, PATHS["similarity"], SLUG)
else:
    print(SKIP)
"""

ANALYSIS = """
# (c) rank view, (d) similarity gaps with 95% bootstrap intervals and the spelling control,
# (e) per-language summary (peaks.csv) and correlations with closeness. Runs without a GPU.
pd.set_option("display.width", 200, "display.max_columns", 30)
r = run_all(OUT_DIR, SUMMARY_CSV)
if r["main"] is not None:
    print("\\nPer-language summary (peaks.csv):")
    print(r["peaks"].round(4).to_string(index=False))
    print("\\nCorrelations with closeness (Holm-adjusted over the family):")
    print(r["correlations"].round(4).to_string(index=False))
    print("\\nThe logit lens reads the English answer from layer", r["decodable_from"])
    if r["ranks"] is not None:
        view = r["ranks"][(r["ranks"]["lang"] == "all") & (r["ranks"]["subset"] == "all")]
        print("\\nMedian ranks, all languages:")
        print(view.pivot_table(index="layer", columns="experiment",
                               values=["median_rank_ind", "median_rank_eng"]).iloc[::3].to_string())
    if r["gaps"] is not None:
        mid = r["gaps"][r["gaps"]["layer"] == "mid"]
        print(f"\\nSimilarity gap (Indonesian minus English) over the middle layers "
              f"{middle_layers(r['similarity']['layer'].max())[0]}-{middle_layers(r['similarity']['layer'].max())[-1]}:")
        print(mid.pivot_table(index="lang", columns="subset", values=["diff", "diff_low", "diff_high", "words"],
                              sort=False).round(4).to_string())
"""

LEARNED = """
# (g) OPTIONAL: a learned lens. One ridge map per layer, from that layer's hidden states to the
# last layer's, fit on NusaX MT sentences (train split, never used as RQ1 prompts) and checked on
# held-out valid sentences, then used to read the main experiment's prompts at every layer.
LEARN_LENS = False       # set True to run it
RIDGE_ALPHA = 0.01       # penalty, relative to the mean variance of each layer's states
if LEARN_LENS and MODEL_READY:
    fit_texts = lens_texts(read_csv(os.path.join(MT_DIR, "train.csv")), 100)
    test_texts = lens_texts(read_csv(os.path.join(MT_DIR, "valid.csv")), 10)
    xtx, xty, n_tokens = ridge_accumulate(model, tokenizer, parts, fit_texts)
    maps = ridge_solve(xtx, xty, RIDGE_ALPHA)
    del xtx, xty
    fit = pd.DataFrame(lens_agreement(model, tokenizer, parts, maps, test_texts))
    fit = fit.assign(model=SLUG, alpha=RIDGE_ALPHA, fit_tokens=n_tokens, seed=SEED)
    fit.to_csv(PATHS["learned_fit"], index=False)
    print(fit.iloc[::3].round(3).to_string(index=False))
    run_tracking(lambda p: learned_layer_probs(model, tokenizer, parts, maps, p), items_by_lang,
                 "english", PATHS["learned"], SLUG, lens="learned")
else:
    print("Learned lens not run (optional): set LEARN_LENS = True" + ("" if MODEL_READY else " on a GPU"))
"""

FINISH_CLUSTER = """
## Next
Run Cells 1-9 with `MODEL_KEY = "gemma"`, restart the kernel, then again with `MODEL_KEY = "qwen"`.
Copy `nlp_rq1/results/gemma-4-E4B/` and `nlp_rq1/results/qwen2.5-7b/` into the repo's `results/rq1/`
and run `python -m rq1.figure` there for the paper figure.
"""

FINISH_LOCAL = """
## Next
With results for both models in `results/rq1/<model>/`, draw the paper figure from the repo root:
`python -m rq1.figure` (or `--width column`). Correlations can also be rerun with James's command,
e.g. `python -m neighbor.stats correlation results/rq1/gemma-4-E4B/peaks.csv --x closeness --y sim_gap_mid`.
"""


EARLY_INTRO = """
## Cell 10 (optional, last): reading the layers the logit lens cannot decode
Three readers from `rq1/early.py`, on the same words, prompts and seed as Cell 5, each saved to
its own CSV and resumable per language. This cell only adds files (`early_*.csv`); nothing above
reads them. It needs Cells 1-4 (the model and the word lists), not Cells 5-9.
- **Retrieval** (fastest): does a word's state retrieve its own Indonesian / English translation
  among the language's sampled words, layer by layer?
- **Patchscope**: paste the word's state into a neutral repeat-the-word prompt; does the model
  read it out as the local, Indonesian or English word?
- **Causal patching** (slowest; correctly translated words only, `PATCH_WORDS` per language): swap
  the word's state for its Indonesian or English translation's, or an unrelated word's; how much
  of the English answer survives? Compare each translation with its own unrelated control.

Rough A100 time per model: retrieval minutes, Patchscope ~20-30 min, patching ~30-60 min.
"""

EARLY_RUN = """
RUN_EARLY = False        # set True to run (on a GPU); the summaries below also work from saved files
EARLY_FILES = {"patchscope": "early_patchscope.csv", "patching": "early_patching.csv",
               "retrieval": "early_retrieval.csv"}
early_paths = {name: os.path.join(OUT_DIR, f) for name, f in EARLY_FILES.items()}
if RUN_EARLY and MODEL_READY:
    print("Patching check (own state pasted back), max logit change:",
          round(check_patching(model, tokenizer, parts), 4))
    run_retrieval(model, tokenizer, items_by_lang, early_paths["retrieval"], SLUG)
    run_patchscope(model, tokenizer, parts, items_by_lang, early_paths["patchscope"], SLUG)
    run_patching(model, tokenizer, parts, items_by_lang, early_paths["patching"], SLUG)

saved = {name: pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else None
         for name, p in early_paths.items()}
if any(df is not None for df in saved.values()):
    for name, table in summarize(**saved).items():
        table.to_csv(os.path.join(OUT_DIR, f"early_{name}_summary.csv"))
        print(f"\\n{name} (every 3rd layer, all languages):")
        print(table.iloc[::3].round(3).to_string())
else:
    print("No early-layer results yet" + ("" if MODEL_READY else " (needs a GPU run; set RUN_EARLY = True there)"))
"""

EARLY_IMPORT = "from rq1.early import check_patching, run_patchscope, run_patching, run_retrieval, summarize\n\n"


def followup(cluster):
    shared = ("import pandas as pd\n\n" + "\n\n".join(
        [stats_source()] + [module_source(m) for m in INLINED])) if cluster else LOCAL_IMPORTS
    cells = [md(INTRO.format(where="Explorer cluster" if cluster else "local",
                             paths=CLUSTER_PATHS if cluster else LOCAL_PATHS))]
    if cluster:
        cells += [md("## Cell 0 (run once, then Kernel → Restart Kernel): install packages"), code(PIP)]
    cells += [
        md("## Cell 1: Setup (the model is the only setting)" + (" — set before any imports" if cluster else "")),
        code(CLUSTER_SETUP if cluster else LOCAL_SETUP),
        md("## Cell 2: Shared code" + (" (a copy of the repo's `rq1` modules and the `neighbor.stats` "
                                        "functions they use, made by `python -m rq1.build_notebooks`; "
                                        "edit those, not this cell)" if cluster else "")),
        code(shared),
        md("## Cell 3: Load the model in bf16 and check the lens\nFinds the final norm, output layer and "
           "soft-capping from the model and its config, asserts the norm matches the hidden size, and checks "
           "that the lens on the last hidden state reproduces the model's own logits."),
        code(LOAD),
        md("## Cell 4: Words and sanity checks ⚠️ check before continuing\nExpect \"Paris\"-like text, "
           "\"house\", \"cat\", and sensible English top-5 tokens. If not, the model is damaged: stop."),
        code(WORDS),
        md("## Cell 5: (a) Main experiment"), code(MAIN),
        md("## Cell 6: (b) Positive control"), code(CONTROL),
        md("## Cell 7: (d) Representation similarity"), code(SIMILARITY),
        md("## Cell 8: (c, d, e) Analysis: rank view, similarity gaps, summary and correlations"), code(ANALYSIS),
        md("## Cell 9 (optional): (g) Learned lens"), code(LEARNED),
        md(FINISH_CLUSTER if cluster else FINISH_LOCAL),
        md(EARLY_INTRO),
        code((module_source("early") + "\n\n" if cluster else EARLY_IMPORT) + EARLY_RUN.strip("\n")),
    ]
    return notebook(cells)


# --- Task 1: the local version of rq1_explorer_v2.ipynb ------------------------------------------

V2_LOCAL = [
    md("""
# RQ1: Does Indonesian surface in Gemma's intermediate layers? (local version of rq1_explorer_v2.ipynb)

The same steps as the Explorer notebook, reading the data from the repo and writing to
`results/rq1/gemma-4-E4B/`. No cluster paths, Google Drive or /scratch.

**Gemma runs only in bf16 on a GPU with 20+ GB.** Without one (a laptop), this notebook is in
**analysis-only mode**: it does not load the model (4-bit damaged its predictions, 8-bit was very
slow), skips the cells that need it, and Cell 7 reproduces the results table and curves from the
saved `rq1_layer_probs.csv` (copied from the cluster). Start the kernel from the repo root or `rq1/`.
"""),
    md("## Cell 1: Paths and environment check"),
    code("""
import os, sys, random, time
ROOT = os.getcwd() if os.path.isdir("rq1") else os.path.dirname(os.getcwd())
assert os.path.isdir(os.path.join(ROOT, "rq1")), "Start the kernel from the repo root or from rq1/"
os.chdir(ROOT)
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from rq1 import MODELS
from rq1.lens import gpu_status

LEXICON_DIR = "data/nusax/lexicon"
USABLE_CSV, SUMMARY_CSV = "eda/tables/usable_words.csv", "eda/tables/summary.csv"
OUT_DIR = "results/rq1/gemma-4-E4B"
os.makedirs(OUT_DIR, exist_ok=True)

GPU_OK, GPU_GB, message = gpu_status()
print(message)
SKIP = "Skipped: needs Gemma on a 20+ GB GPU (analysis-only mode)."
"""),
    md("## Cell 2: Load Gemma at full precision and the logit-lens parts (GPU only)"),
    code("""
MODEL_ID = MODELS["gemma"]["id"]
MODEL_READY = False
if GPU_OK:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    except Exception as e:
        print("Text-only class failed:", type(e).__name__, e)
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    text_cfg   = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    final_norm = model.get_submodule("model.language_model.norm")   # the real final norm
    lm_head    = model.get_output_embeddings()
    softcap    = getattr(text_cfg, "final_logit_softcapping", None)
    assert final_norm.weight.shape[0] == text_cfg.hidden_size, "Wrong final norm"
    MODEL_READY = True
    print("Loaded:", type(model).__name__, "| layers:", text_cfg.num_hidden_layers, "| softcap:", softcap)
else:
    print(SKIP)
"""),
    md("## Cell 3: Logit lens and prompt helpers"),
    code("""
def layer_probs(prompt):
    with torch.no_grad():
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        states = model(**inputs, output_hidden_states=True).hidden_states   # embeddings + every layer
        probs = []
        for i, h in enumerate(states):
            h = h[0, -1]
            if i < len(states) - 1:                 # last entry is already normalized
                h = final_norm(h)
            logits = lm_head(h).float()
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            probs.append(F.softmax(logits, dim=-1))
        return torch.stack(probs)                   # (layers + 1, vocab)

def top_tokens(prompt, k=5):
    with torch.no_grad():
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        return model(**inputs).logits[0, -1].float().topk(k).indices.tolist()

def make_prompt(label, query, examples):
    lines = [f'{label}: "{ex["local"]}" - English: "{ex["eng"][0]}"' for ex in examples]
    lines.append(f'{label}: "{query["local"]}" - English: "')
    return "\\n".join(lines)
"""),
    md("## Cell 4: Load words and apply the filters\nThe first-token filters need the tokenizer, so "
       "they run only with the model; the data files load either way."),
    code("""
LANG_NAMES = {"min": "Minangkabau", "bjn": "Banjarese", "ban": "Balinese", "jav": "Javanese",
              "sun": "Sundanese", "nij": "Ngaju", "ace": "Acehnese", "mad": "Madurese",
              "bbc": "Toba Batak", "bug": "Buginese"}          # closest to farthest
N_SHOT = 5

# keep_default_na=False: "nan" (Minangkabau) and "na" (Toba Batak) are real words
usable  = pd.read_csv(USABLE_CSV, keep_default_na=False)
summary = pd.read_csv(SUMMARY_CSV, keep_default_na=False).set_index("lang")
eng_lex = pd.read_csv(f"{LEXICON_DIR}/english.csv", keep_default_na=False)

english_senses = {}
for ind, eng in zip(eng_lex["indonesian"], eng_lex["english"]):
    ind, eng = str(ind).lower().strip(), str(eng).lower().strip()
    if ind and eng and len(eng.split()) == 1:
        english_senses.setdefault(ind, set()).add(eng)

def first_token(word):
    ids = tokenizer(word, add_special_tokens=False)["input_ids"]
    return ids[0] if ids else None

def build_items(lang):
    rows = usable[usable["lang"] == lang]
    items, seen = [], set()
    for local, ind in zip(rows["local"], rows["indonesian"]):
        local, ind = str(local).strip(), str(ind).strip()
        senses = sorted(english_senses.get(ind.lower(), []))
        if local.lower() in seen or not senses:
            continue
        ind_tok, local_tok = first_token(ind), first_token(local)
        eng_toks = sorted({first_token(e) for e in senses} - {None})
        if ind_tok is None or ind_tok in eng_toks or local_tok == ind_tok:
            continue
        seen.add(local.lower())
        items.append({"local": local, "ind": ind, "eng": senses, "ind_tok": ind_tok, "eng_toks": eng_toks})
    return items

def examples_for(item, pool, as_indonesian=False):
    # examples never share the query's Indonesian meaning, so the answer can't leak
    candidates = [x for x in pool if x["ind"].lower() != item["ind"].lower()]
    examples = random.sample(candidates, N_SHOT)
    if as_indonesian:
        examples = [{**ex, "local": ex["ind"]} for ex in examples]
    return examples

if MODEL_READY:
    items_by_lang = {lang: build_items(lang) for lang in LANG_NAMES}
    for lang, items in items_by_lang.items():
        print(f"{lang}: {len(items)} words")
else:
    print(SKIP)
"""),
    md("## Cell 5: Sanity checks ⚠️ check before continuing"),
    code("""
if MODEL_READY:
    def generate(prompt, n=6):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=n, do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:])

    print("1:", repr(generate("The capital of France is")))
    print("2:", repr(generate('French: "chat" - English: "cat"\\nFrench: "chien" - English: "dog"\\nFrench: "maison" - English: "')))
    print("3:", repr(generate('Indonesian: "rumah" - English: "house"\\nIndonesian: "anjing" - English: "dog"\\nIndonesian: "kucing" - English: "')))
    random.seed(1)
    pool = items_by_lang["ban"]
    for item in random.sample(pool, 12):
        prompt = make_prompt("Indonesian", {**item, "local": item["ind"]}, examples_for(item, pool, as_indonesian=True))
        print(f'{item["ind"]:>14} | expected {item["eng"][:4]} | model top-5 {[tokenizer.decode([t]) for t in top_tokens(prompt)]}')
else:
    print(SKIP)
"""),
    md("## Cell 6: Full run (GPU only; resumes per language)"),
    code("""
MAX_WORDS = 150
RESULTS_CSV = f"{OUT_DIR}/rq1_layer_probs.csv"
if MODEL_READY:
    done = set(pd.read_csv(RESULTS_CSV, keep_default_na=False)["lang"]) if os.path.exists(RESULTS_CSV) else set()
    for lang, label in LANG_NAMES.items():
        if lang in done:
            print(lang, "already done"); continue
        random.seed(0)
        pool = items_by_lang[lang]
        rows = []
        for item in random.sample(pool, min(MAX_WORDS, len(pool))):
            probs = layer_probs(make_prompt(label, item, examples_for(item, pool)))
            p_ind = probs[:, item["ind_tok"]].cpu().numpy()
            p_eng = probs[:, item["eng_toks"]].sum(dim=-1).cpu().numpy()
            correct = int(probs[-1].argmax()) in item["eng_toks"]
            for layer, (pi, pe) in enumerate(zip(p_ind, p_eng)):
                rows.append({"lang": lang, "local": item["local"], "layer": layer,
                             "p_ind": float(pi), "p_eng": float(pe), "correct": correct})
        pd.DataFrame(rows).to_csv(RESULTS_CSV, mode="a", header=not os.path.exists(RESULTS_CSV), index=False)
        print(f"{lang}: saved {len(rows) // len(p_ind)} words")
else:
    print(SKIP, "Using the saved", RESULTS_CSV if os.path.exists(RESULTS_CSV) else "(missing!) results")
"""),
    md("## Cell 7: Results (runs without a GPU, from the saved CSV)\nPer language: words, final-layer "
       "accuracy, and the Indonesian peak on all words and on correctly translated words. Spearman's rho "
       "uses James's `neighbor.stats.rank_correlation` (exact permutation p-value) on unrounded values."),
    code("""
import matplotlib.pyplot as plt
from neighbor.stats import rank_correlation

results = pd.read_csv(RESULTS_CSV, keep_default_na=False)
results["correct"] = results["correct"].astype(str).str.lower().eq("true")

def peak_stats(df):
    curve = df.groupby("layer")["p_ind"].mean()
    return curve.max(), int(curve.idxmax())

rows = []
for lang in LANG_NAMES:
    d = results[results["lang"] == lang]
    words = d.drop_duplicates("local")
    dc = d[d["correct"]]
    peak_all, layer_all = peak_stats(d)
    peak_ok, layer_ok = peak_stats(dc) if len(dc) else (np.nan, np.nan)
    rows.append({"lang": lang, "word_share": float(summary.loc[lang, "word_share"]), "words": len(words),
                 "accuracy": round(words["correct"].mean(), 3), "correct_words": int(words["correct"].sum()),
                 "peak_ind_all": peak_all, "peak_layer_all": layer_all,
                 "peak_ind_correct": peak_ok, "peak_layer_correct": layer_ok})
table = pd.DataFrame(rows)
table.to_csv(f"{OUT_DIR}/rq1_summary.csv", index=False)
print(table.round(4).to_string(index=False))

for y in ("peak_ind_all", "peak_layer_all"):
    r = rank_correlation(table["word_share"], table[y])
    print(f"Spearman (closeness vs {y}): rho = {r.value:.2f}, exact p = {r.p:.3f}")

means = results.groupby(["lang", "layer"])[["p_ind", "p_eng"]].mean().reset_index()
fig, axes = plt.subplots(2, 5, figsize=(18, 6), sharex=True, sharey=True)
for ax, lang in zip(axes.flat, LANG_NAMES):
    d = means[means["lang"] == lang]
    ax.plot(d["layer"], d["p_eng"], label="English")
    ax.plot(d["layer"], d["p_ind"], label="Indonesian")
    ax.set_title(f"{lang} (share {float(summary.loc[lang, 'word_share']):.2f})")
axes[0, 0].legend()
fig.supxlabel("Layer"); fig.supylabel("Mean probability")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/rq1_layer_curves.png", dpi=150)
plt.show()
"""),
    md("## Cells 8-10: the first exploratory checks (GPU only)\nPositive control, rank view and "
       "representation similarity as first tried. They are rerun properly, on all ten languages and saved "
       "to CSV, in `rq1_followup_local.ipynb` / `rq1_followup_cluster.ipynb`."),
    code("""
if MODEL_READY:
    def make_prompt_to_ind(label, query, examples):
        lines = [f'{label}: "{ex["local"]}" - Indonesian: "{ex["ind"]}"' for ex in examples]
        lines.append(f'{label}: "{query["local"]}" - Indonesian: "')
        return "\\n".join(lines)

    random.seed(0)
    rows = []
    for lang in ["jav", "sun", "min"]:
        pool = items_by_lang[lang]
        for item in random.sample(pool, 100):
            probs = layer_probs(make_prompt_to_ind(LANG_NAMES[lang], item, examples_for(item, pool)))
            correct = int(probs[-1].argmax()) == item["ind_tok"]
            p_ind = probs[:, item["ind_tok"]].cpu().numpy()
            p_eng = probs[:, item["eng_toks"]].sum(dim=-1).cpu().numpy()
            for layer, (pi, pe) in enumerate(zip(p_ind, p_eng)):
                rows.append({"lang": lang, "layer": layer, "p_ind": pi, "p_eng": pe, "correct": correct})
    control = pd.DataFrame(rows)
    ok = control[control["correct"]]
    print(ok.groupby("layer")[["p_eng", "p_ind"]].mean().loc[[0, 10, 20, 25, 30, 33, 36, 38, 40, 41, 42]].round(4))
else:
    print(SKIP)
"""),
    code("""
if MODEL_READY:
    def layer_ranks(prompt, target_toks):
        probs = layer_probs(prompt)
        target_p = probs[:, target_toks].max(dim=-1).values
        return ((probs > target_p[:, None]).sum(dim=-1) + 1).cpu().numpy()

    random.seed(0)
    for lang in ["min", "jav", "bug"]:
        pool, ranks_ind, ranks_eng = items_by_lang[lang], [], []
        for item in random.sample(pool, 50):
            prompt = make_prompt(LANG_NAMES[lang], item, examples_for(item, pool))
            ranks_ind.append(layer_ranks(prompt, [item["ind_tok"]]))
            ranks_eng.append(layer_ranks(prompt, item["eng_toks"]))
        plt.plot(np.median(ranks_eng, axis=0), label=f"{lang} English")
        plt.plot(np.median(ranks_ind, axis=0), "--", label=f"{lang} Indonesian")
    plt.yscale("log"); plt.gca().invert_yaxis()
    plt.xlabel("Layer"); plt.ylabel("Median rank (top = better)"); plt.legend(); plt.show()
else:
    print(SKIP)
"""),
    code("""
if MODEL_READY:
    def word_states(word):
        with torch.no_grad():
            inputs = tokenizer(f'Word: "{word}', return_tensors="pt").to(model.device)
            states = model(**inputs, output_hidden_states=True).hidden_states
        return torch.stack([h[0, -1].float() for h in states])

    def cos(a, b):
        return F.cosine_similarity(a, b, dim=-1).cpu().numpy()

    random.seed(0)
    for lang in ["min", "jav", "bug"]:
        pool = items_by_lang[lang]
        gap_ind, gap_eng = [], []
        for item in random.sample(pool, 50):
            other = random.choice([x for x in pool if x["ind"] != item["ind"]])
            local = word_states(item["local"])
            gap_ind.append(cos(local, word_states(item["ind"])) - cos(local, word_states(other["ind"])))
            gap_eng.append(cos(local, word_states(item["eng"][0])) - cos(local, word_states(other["eng"][0])))
        plt.plot(np.mean(gap_ind, axis=0), "--", label=f"{lang} vs Indonesian")
        plt.plot(np.mean(gap_eng, axis=0), label=f"{lang} vs English")
    plt.axhline(0, color="gray", lw=0.5)
    plt.xlabel("Layer"); plt.ylabel("Similarity above unrelated-word baseline"); plt.legend(); plt.show()
else:
    print(SKIP)
"""),
]


# --- the batch script (sbatch rq1/rq1_cluster.sbatch) ---------------------------------------------

SCRIPT_HEAD = '''#!/usr/bin/env python
"""RQ1 on the Explorer cluster as a batch job: everything the cluster notebook does, without Jupyter.

GENERATED by `python -m rq1.build_notebooks` from the repo's rq1 modules; edit those, not this file.

    sbatch rq1_cluster.sbatch          # submit from /home/<user>/nlp_rq1 (see that file)
    python -u rq1_cluster_run.py --models gemma qwen [--skip-early] [--learned-lens]

Same folders as the notebooks: data in /home/<user>/nlp_rq1 (lexicon/, usable_words.csv,
summary.csv; mt/ only for --learned-lens), model cache in /scratch/<user>/hf_cache, results in
/home/<user>/nlp_rq1/results/<model>/. For each model, in order: load in bf16 (never 4/8-bit;
exits if the GPU has under 20 GB), check the lens, the sanity prints, (a) main experiment,
(b) positive control, (d) similarity, (c, e) analysis, then the early-layer readers of Cell 10
(retrieval, Patchscope, causal patching) and, with --learned-lens, the optional learned lens.
Every run saves per language and resumes, so resubmitting the job continues where it stopped.
A failure in one model is logged and the next model still runs.
"""

import os

SCRATCH = f"/scratch/{os.environ['USER']}"
os.environ["HF_HOME"] = f"{SCRATCH}/hf_cache"      # must be set BEFORE importing transformers
CACHE_DIR = os.environ["HF_HOME"]
os.makedirs(CACHE_DIR, exist_ok=True)

DATA_DIR = f"/home/{os.environ['USER']}/nlp_rq1"
USABLE_CSV = f"{DATA_DIR}/usable_words.csv"
SUMMARY_CSV = f"{DATA_DIR}/summary.csv"
ENGLISH_CSV = f"{DATA_DIR}/lexicon/english.csv"
MT_DIR = f"{DATA_DIR}/mt"
LEGACY_MAIN = f"{DATA_DIR}/results/rq1_layer_probs.csv"
RESULTS_ROOT = f"{DATA_DIR}/results"

import argparse
import gc
import sys
import traceback

import pandas as pd
'''

SCRIPT_MAIN = '''
# ---- the job ------------------------------------------------------------------------------

EARLY_FILES = {"patchscope": "early_patchscope.csv", "patching": "early_patching.csv",
               "retrieval": "early_retrieval.csv"}


def stamp(message):
    print(f"\\n[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def sanity(model, tokenizer, items_by_lang):
    """Cell 4's checks, printed for the log: expect Paris-like text, 'house', 'cat', sensible top-5."""
    print("1:", repr(generate(model, tokenizer, "The capital of France is")))
    print("2:", repr(generate(model, tokenizer, 'French: "chat" - English: "cat"\\nFrench: "chien" - English: "dog"\\nFrench: "maison" - English: "')))
    print("3:", repr(generate(model, tokenizer, 'Indonesian: "rumah" - English: "house"\\nIndonesian: "anjing" - English: "dog"\\nIndonesian: "kucing" - English: "')))
    for item, examples in sample_run(items_by_lang["ban"], 12, seed=1):
        query = {**item, "local": item["ind"]}
        shots = [{**ex, "local": ex["ind"]} for ex in examples]
        top = top_tokens(model, tokenizer, make_prompt("Indonesian", query, shots))
        print(f'{item["ind"]:>14} | expected {item["eng"][:4]} | top-5 {[tokenizer.decode([t]) for t in top]}')


def run_model(key, args):
    import torch

    slug = MODELS[key]["slug"]
    out_dir = os.path.join(RESULTS_ROOT, slug)
    os.makedirs(out_dir, exist_ok=True)
    paths = {name: os.path.join(out_dir, f) for name, f in FILES.items()}

    stamp(f"{MODELS[key]['id']}: loading in bf16")
    model, tokenizer = load_model(key, cache_dir=CACHE_DIR)
    parts = lens_parts(model)
    gap = check_lens(model, tokenizer, parts)
    info = write_info(out_dir, key, model, tokenizer, parts, lens_check_max_gap=gap)
    print(f"layers {parts['n_layers']} | final norm {parts['norm_name']} | softcap {parts['softcap']} "
          f"| lens check gap {gap:.4f} | commit {info['commit']}", flush=True)

    items_by_lang = items_for_model(read_csv(USABLE_CSV), english_senses(read_csv(ENGLISH_CSV)), tokenizer)
    print({lang: len(items) for lang, items in items_by_lang.items()})
    sanity(model, tokenizer, items_by_lang)

    probs_fn = lambda prompt: layer_probs(model, tokenizer, parts, prompt)
    stamp("(a) main experiment")
    run_tracking(probs_fn, items_by_lang, "english", paths["main"], slug)
    if key == "gemma":
        print("Against the first run:", compare_with_first_run(LEGACY_MAIN, paths["main"]))
    stamp("(b) positive control")
    run_tracking(probs_fn, items_by_lang, "indonesian", paths["control"], slug)
    stamp("(d) similarity")
    run_similarity(model, tokenizer, items_by_lang, paths["similarity"], slug)

    stamp("(c, e) analysis")
    pd.set_option("display.width", 200, "display.max_columns", 30)
    r = run_all(out_dir, SUMMARY_CSV)
    print(r["peaks"].round(4).to_string(index=False))
    print(r["correlations"].round(4).to_string(index=False))
    print("The logit lens reads the English answer from layer", r["decodable_from"], flush=True)

    if not args.skip_early:
        try:
            early_paths = {name: os.path.join(out_dir, f) for name, f in EARLY_FILES.items()}
            stamp("Cell 10: patching check")
            print("own state pasted back, max logit change:", round(check_patching(model, tokenizer, parts), 4))
            stamp("Cell 10: retrieval")
            run_retrieval(model, tokenizer, items_by_lang, early_paths["retrieval"], slug)
            stamp("Cell 10: Patchscope")
            run_patchscope(model, tokenizer, parts, items_by_lang, early_paths["patchscope"], slug)
            stamp("Cell 10: causal patching")
            run_patching(model, tokenizer, parts, items_by_lang, early_paths["patching"], slug)
            saved = {name: pd.read_csv(p, keep_default_na=False) for name, p in early_paths.items()}
            for name, table in summarize(**saved).items():
                table.to_csv(os.path.join(out_dir, f"early_{name}_summary.csv"))
                print(f"\\n{name}:\\n" + table.iloc[::3].round(3).to_string(), flush=True)
        except Exception:
            print("Cell 10 failed; the main results are saved:\\n" + traceback.format_exc(), flush=True)

    if args.learned_lens:
        try:
            stamp("(g) learned lens")
            fit_texts = lens_texts(read_csv(os.path.join(MT_DIR, "train.csv")), 100)
            test_texts = lens_texts(read_csv(os.path.join(MT_DIR, "valid.csv")), 10)
            xtx, xty, n_tokens = ridge_accumulate(model, tokenizer, parts, fit_texts)
            maps = ridge_solve(xtx, xty, 0.01)
            del xtx, xty
            fit = pd.DataFrame(lens_agreement(model, tokenizer, parts, maps, test_texts))
            fit.assign(model=slug, alpha=0.01, fit_tokens=n_tokens, seed=SEED).to_csv(paths["learned_fit"], index=False)
            run_tracking(lambda p: learned_layer_probs(model, tokenizer, parts, maps, p), items_by_lang,
                         "english", paths["learned"], slug, lens="learned")
        except Exception:
            print("Learned lens failed:\\n" + traceback.format_exc(), flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    stamp(f"{slug}: done. Results in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="RQ1 experiments on the cluster")
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=["gemma", "qwen"])
    parser.add_argument("--skip-early", action="store_true", help="skip Cell 10 (retrieval, Patchscope, patching)")
    parser.add_argument("--learned-lens", action="store_true", help="also fit the optional learned lens (needs mt/)")
    args = parser.parse_args()

    ok, _, message = gpu_status()
    print(message, flush=True)
    if not ok:
        sys.exit("Stopping: this job needs a GPU with 20+ GB (A100, H100, H200 or L40S).")
    failed = []
    for key in args.models:
        try:
            run_model(key, args)
        except Exception:
            failed.append(key)
            print(f"{key} failed:\\n" + traceback.format_exc(), flush=True)
    stamp("finished" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
'''


def cluster_script():
    """rq1_cluster_run.py: the cluster notebook's code as one self-contained script."""
    shared = "\n\n".join([stats_source()] + [module_source(m) for m in (*INLINED, "early")])
    return SCRIPT_HEAD + "\n\n" + shared + "\n" + SCRIPT_MAIN


def main():
    outputs = {"rq1_followup_cluster.ipynb": followup(cluster=True),
               "rq1_followup_local.ipynb": followup(cluster=False),
               "rq1_local.ipynb": notebook(V2_LOCAL)}
    for name, nb in outputs.items():
        path = RQ1 / name
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("Wrote", path.relative_to(ROOT))
    path = RQ1 / "rq1_cluster_run.py"
    path.write_text(cluster_script(), encoding="utf-8", newline="\n")
    print("Wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
