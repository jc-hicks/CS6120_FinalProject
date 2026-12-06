"""RQ1: does Indonesian surface in a model's layers before English?

    rq1.words        lexicon items, the word filters, few-shot prompts
    rq1.lens         model loading (bf16 only), the logit lens, word states
    rq1.experiments  the GPU runs, saved to CSV and resumable per language
    rq1.analysis     tables and statistics from the saved CSVs (no GPU)
    rq1.figure       the paper figure: python -m rq1.figure
    rq1.build_notebooks  regenerates the notebooks from these modules

The Explorer notebook (rq1_followup_cluster.ipynb) carries a copy of these
modules, made by rq1.build_notebooks, because the cluster folder holds only
the data and not the repo. Edit the modules, then rebuild the notebooks.
"""

# Closest to farthest from Indonesian (word share, eda/tables/summary.csv).
LANG_NAMES = {"min": "Minangkabau", "bjn": "Banjarese", "ban": "Balinese", "jav": "Javanese",
              "sun": "Sundanese", "nij": "Ngaju", "ace": "Acehnese", "mad": "Madurese",
              "bbc": "Toba Batak", "bug": "Buginese"}

# The experiment models. Gemma is pinned to the commit RQ2 and RQ3 use
# (neighbor.translation.REVISION; a test checks they agree). Qwen is recorded
# by the commit it resolves to, in each run's run_info.json.
MODELS = {
    "gemma": {"id": "google/gemma-4-E4B", "revision": "11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd",
              "slug": "gemma-4-E4B"},
    "qwen": {"id": "Qwen/Qwen2.5-7B", "revision": None, "slug": "qwen2.5-7b"},
}

N_WORDS = 150        # words per language
N_SHOT = 5           # few-shot examples per prompt
SAMPLE_SEED = 0      # word and example sampling, as in the first Gemma run
SEED = 6120          # the project seed (neighbor.stats.SEED), for bootstraps
MIN_GPU_GB = 20      # below this the models would need 4/8-bit loading, which we never use
SPELLING_DISTANCE = 0.5   # spelling control: normalized edit distance local vs Indonesian

# File names inside each model's results folder.
FILES = {
    "main": "main_layer_probs.csv",          # local -> English
    "control": "control_layer_probs.csv",    # local -> Indonesian (positive control)
    "similarity": "similarity.csv",          # per word and layer
    "learned": "learned_lens_probs.csv",     # optional learned lens
    "learned_fit": "learned_lens_fit.csv",
    "legacy_main": "rq1_layer_probs.csv",    # the first Gemma run (rq1_explorer_v2.ipynb)
    "info": "run_info.json",
    # analysis outputs
    "curves": "layer_curves.csv",
    "ranks": "rank_view.csv",
    "similarity_gap": "similarity_gap.csv",
    "peaks": "peaks.csv",                    # one row per language: neighbor.stats input
    "correlations": "correlations.csv",
}
