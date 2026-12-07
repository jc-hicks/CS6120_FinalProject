# Lost in the Neighbor: Indonesian as a Hidden Pivot in LLM Translation

CS6120 final project by James Hicks, Yoga Srinivas Reddy Kasireddy and Nishad
Mansoor.

## Using the data in a notebook

The dataset is included in this repo and the loader only needs the Python
standard library (tested on Python 3.9 and 3.14), so there is nothing to download
or install.

Local notebook, with the kernel started from the repo root:

```python
from neighbor.data import load_sentences, load_lexicon
```

Colab:

```python
!git clone https://github.com/jc-hicks/CS6120_FinalProject.git
%cd CS6120_FinalProject
from neighbor.data import load_sentences, load_lexicon
```

Sentences, with the official splits and sentiment labels:

```python
# Rows where both languages are usable: the usual input for translation.
test = load_sentences("test", languages=("javanese", "english"))
row = test[0]
row.id, row.split, row.label     # sentence id, "test", sentiment label
row.text["javanese"]             # source
row.text["english"]              # reference

train = load_sentences("train")  # All 12 languages. Flagged cells are left out.
```

Lexicon, one entry per local form and Indonesian headword:

```python
entry = load_lexicon("javanese")[0]
entry.local, entry.indonesian, entry.english   # "awu", "abu", ("ash", "char", ...)
```

For a DataFrame, flatten the rows first:

```python
import pandas as pd
df = pd.DataFrame(
    {"id": r.id, "split": r.split, "label": r.label, **r.text}
    for r in load_sentences()
)
```

Some source cells are unusable and are left out by default. See
[data/README.md](data/README.md) for what the loader changes and why.

## Exploratory analysis

[eda_rq3.ipynb](eda_rq3.ipynb) checks RQ3's feasibility (sentiment-word
coverage, substitutes, label dependence) and ends with a summary of findings.
Its tables and figures are in [results/eda/](results/eda/). Besides pandas,
scikit-learn and matplotlib it needs `pip install vaderSentiment`.

`neighbor.lexicon` finds lexicon words in sentences and labels them shared,
near-cognate or local-only against the Indonesian parallel, for RQ3.
`neighbor.words` is RQ2's labeler: it labels every word of a sentence, including
names and numbers.

## RQ1

RQ1 asks whether Indonesian surfaces in a model's layers before English when it
translates a local word, and more so for languages closer to Indonesian. The
code is the `rq1` package; results are in `results/rq1/<model>/`
(`gemma-4-E4B/`, `qwen2.5-7b/`), the figure in `results/rq1/figures/`.

**Models.** The base `google/gemma-4-E4B` (pinned to the same commit as
`neighbor.translation`) and, as the robustness model, the base
`Qwen/Qwen2.5-7B`. Both run only in bf16 on a GPU with 20 GB or more: 4-bit
loading damaged Gemma's predictions and 8-bit was very slow, so there is no
quantized path. `rq1.lens.lens_parts` finds each model's final norm (Gemma's
is `model.language_model.norm`, Qwen's `model.norm`), output layer and logit
soft-capping (Gemma 30.0, Qwen none), and `check_lens` confirms the lens on the
last hidden state reproduces the model's own logits.

**Words and prompts.** Usable lexicon words (eda/tables/usable_words.csv) are
kept when the Indonesian and English first tokens differ and the local word's
first token differs from the Indonesian one, with duplicates skipped; the
filters use each model's tokenizer. Prompts are five lexicon pairs, never
sharing the query's Indonesian meaning, then the query. 150 words per
language, sampled with seed 0; bootstraps use the project seed 6120.

**Notebooks.**
[rq1/rq1_followup_cluster.ipynb](rq1/rq1_followup_cluster.ipynb) runs
everything on the Explorer cluster (data in `/home/<user>/nlp_rq1`, model cache
in `/scratch/<user>/hf_cache`, results in `nlp_rq1/results/<model>/`); set
`MODEL_KEY` to `"gemma"`, then `"qwen"`, and copy the result folders into
`results/rq1/`. It carries a copy of the `rq1` modules, because the cluster
folder holds no repo: edit the modules, then rebuild it with
`python3 -m rq1.build_notebooks`.
To run it as a batch job instead of in Jupyter, copy
[rq1/rq1_cluster_run.py](rq1/rq1_cluster_run.py) (generated the same way, same
folders) and [rq1/rq1_clusterh200.sh](rq1/rq1_clusterh200.sh) into
`/home/<user>/nlp_rq1`, put your email in the sbatch file, and run
`sbatch rq1_clusterh200.sh` there; it runs both models and Cell 10, and
resubmitting resumes where it stopped.
[rq1/rq1_followup_local.ipynb](rq1/rq1_followup_local.ipynb) runs the same
cells on the repo and, without a large enough GPU, only the analysis.
[rq1/rq1_local.ipynb](rq1/rq1_local.ipynb) is the local version of the first
cluster notebook, [rq1/rq1_explorer_v2a100.ipynb](rq1/rq1_explorer_v2a100.ipynb).

Each model's folder gets, per word and layer: `main_layer_probs.csv` (local to
English: Indonesian and English probability and rank, final-layer
correctness), `control_layer_probs.csv` (local to Indonesian, with English
never in the prompt) and `similarity.csv` (cosine similarity of the word's
hidden states to its Indonesian translation and to its best English sense).
The French noise floor of the proposal is replaced by an unrelated-word
baseline: each similarity is measured above the local word's similarity to the
translation of another, unrelated lexicon word. `rq1.analysis.run_all` (Cell 8)
then writes the layer curves, the rank view, the similarity gaps with 95%
bootstrap intervals (also on words whose local and Indonesian spellings differ
by a normalized edit distance of at least 0.5), `peaks.csv` with one row per
language, and `correlations.csv`. `peaks.csv` is the input of the shared
correlation command, for the peak layer and for the middle-layer similarity
gap:

```
python3 -m neighbor.stats correlation results/rq1/gemma-4-E4B/peaks.csv --x closeness --y sim_gap_mid
```

**Figure.** `python3 -m rq1.figure` (needs matplotlib) draws an overview of
RQ1 as a network diagram, one panel per model: the layers, grouped into eight
blocks, as columns of Indonesian and English nodes between an input and an
output node. With Cell 10's results, a node is the share of words whose hidden
state is nearest to that translation (retrieval, printed above the node, one
scale for both models), the bold path follows the nearer translation, and under
each block is the share of words whose answer survives swapping in the
Indonesian or English state (causal patching; "word already read" once even an
unrelated word no longer breaks the answer). Without Cell 10 the nodes fall
back to Patchscope read-outs or to the similarity gap. Orange rings show the
logit lens's P(English) where it can decode, and undecodable blocks are
hatched. The nodes are measured read-outs, not neurons. It writes
`results/rq1/figures/rq1_layers.pdf` and `.png`; `--width column` fits one ACL
column, and `--style strips` draws the earlier strip version.

**Paper figure and table.** `python -m rq1.paper` writes the final paper's
RQ1 figure (`results/rq1/figures/rq1_paper_layers.pdf`: logit lens, retrieval
and causal patching by layer for both models), its per-language table
(`rq1_paper_table.tex`) and every number the text quotes
(`rq1_paper_numbers.csv`) from `results/rq1/<model>/`. The final paper is in
[final_submission/](final_submission/) (`latexmk -pdf acl2023.tex` there).

## RQ3

RQ3 runs on Minangkabau, Balinese, Ngaju, Toba Batak and Buginese (closest to
Indonesian first), over all splits.

**Classifier.** `neighbor.sentiment` wraps the English classifier that labels
the translations, `cardiffnlp/twitter-roberta-base-sentiment-latest`, pinned to
one commit. It needs `pip install torch transformers`, and downloads the model
(about 500 MB) on first use. `python3 -m rq3.validate_classifier` scores it on
NusaX's human English references (0.864 test accuracy, against 0.745 for the
bag-of-words baseline) and saves its label for every reference.

**Inputs.** `python3 -m rq3.build_inputs` (needs `pip install vaderSentiment`)
writes:

- [results/few_shot.csv](results/few_shot.csv): the five training sentences in
  every translation prompt, shared with RQ2. Drawn with a fixed seed, 2
  negative, 1 neutral and 2 positive, outside RQ3's clean sample and 10-35
  English words long.
- [results/rq3/variants.csv](results/rq3/variants.csv): 852 clean sentences,
  each as the original, with its local-only sentiment words replaced by their
  Indonesian equivalents, and by their English ones. All of a sentence's clean
  words are replaced at once, by the word as it appears in the Indonesian
  sentence or the English reference.
- [results/rq3/substitutions.csv](results/rq3/substitutions.csv): one row per
  replaced word. `flags` marks substitutes that may belong to another word of
  the sentence (13% of sentences), for review.

Those sentences, and every substitute matched through an affix, were reviewed
by hand.
[results/rq3/substitution_review.csv](results/rq3/substitution_review.csv)
records the decision and reason for each. The analyses leave out the 11
sentences marked "drop", where a substitute is not an equivalent of its local
word. An example is English "kinda", matched as an affixed form of "kind".

Every clean word was also read in context, because the polarity rule takes a
word's polarity from any of its Indonesian headwords and so lets through some
words that carry no sentiment where they are used, such as *terima kasih*
closing a notice ("Thank you.").
[results/rq3/sentiment_review.csv](results/rq3/sentiment_review.csv) lists
those 117 word uses with a reason for each. The analyses leave out the 96
sentences where they are the only clean words, and leave the rest out of the
lost-word check. `rq3.review` reads both files.

`rq3.sample` holds the clean-sample rules moved from
[eda_rq3.ipynb](eda_rq3.ipynb), including the `NOT_SENTIMENT` exclusion list,
and reproduces the notebook's counts.

**Flips.** `rq3.flips` defines them. The primary definition only counts
sentences whose human reference the classifier labels correctly, and a
translation flips when its label differs from gold. As a robustness check,
every sentence counts and a translation flips when its label differs from the
reference's. Comparing each translation with gold on every sentence is avoided:
where the classifier misreads the reference, a substitution that restores the
sentiment word would count as causing a flip.

**Translation.** `neighbor.translation` translates with the base
`google/gemma-4-E4B`, pinned to one commit: a five-shot prompt built from
[results/few_shot.csv](results/few_shot.csv), greedy decoding, and the first
line of output as the translation. RQ2's unmasked baseline should use the same
module, so RQ3's original condition and RQ2's baseline are the same
translations. The model needs a GPU with about 16 GB free, such as a Colab L4
or A100. On an Apple GPU it needs about 10.4 GB, because its 5.6 GB per-layer
embedding table is read from the checkpoint file as needed (`load_mapped`; the
values and arithmetic are unchanged), so a 24 GB Mac can run it.

`python3 -m rq3.translate --pilot 20` translates the first 20 sentences per
language; without `--pilot` it does all 2,556 translations into
[results/rq3/translations.csv](results/rq3/translations.csv), resuming where it
stopped if interrupted. On Colab,
[rq3_translate_colab.ipynb](rq3_translate_colab.ipynb) runs the same commands
and saves to Google Drive; it does not work outside Colab.

**Second model.** The proposal feedback suggested evaluating other off-the-shelf
LLMs, so `neighbor.translation.MODELS` also holds `Qwen/Qwen3-4B-Base`, pinned
to one commit. It is a base model of similar size with a standard architecture,
and about 8 GB in bf16, so it runs on a 24 GB Mac without the loader Gemma
needs. `--model qwen3-4b` on `rq3.translate`, `rq3.analyze` and `rq3.figure`
uses it, with every result in
[results/rq3/qwen3-4b/](results/rq3/qwen3-4b/). Gemma stays the default.
`python3 -m rq3.figure --combined` draws both models side by side on one scale,
two columns wide, as
[results/rq3/flip_rates_models.pdf](results/rq3/flip_rates_models.pdf) for the
paper.

`python3 -m rq3.translate --all-sentences` translates every sentence of the RQ3
languages (or those given with `--languages`) in its original form, except the
five few-shot examples, into
[results/original_translations.csv](results/original_translations.csv). This
is also RQ2's unmasked baseline. The original translations already in
results/rq3/translations.csv are copied in rather than redone, so the two sets
are identical.

**Analysis.** `python3 -m rq3.analyze` labels every translation, counts flips
under both definitions, and compares how often each substitution repairs an
original flip (exact McNemar test). It also checks whether flips concentrate
where the original translation lost a clean word, and how often a clean word
was left untranslated. It writes
[results/rq3/translation_labels.csv](results/rq3/translation_labels.csv),
[results/rq3/flip_rates.csv](results/rq3/flip_rates.csv),
[results/rq3/repairs.csv](results/rq3/repairs.csv) and
[results/rq3/statistics.csv](results/rq3/statistics.csv), the other tests
behind the findings.
`python3 -m rq3.figure` (needs `pip install matplotlib`) then draws the flip
rates per language and version, with 95% Wilson intervals, as the paper figure
[results/rq3/flip_rates.pdf](results/rq3/flip_rates.pdf), plus a PNG.

`python3 -m rq3.local_only` then uses RQ2's labeler to check whether flipped
sentences have a larger share of local-only words than other sentences of the
same language and gold label, so it also covers sentiment words the lexicon
misses. It writes [results/rq3/local_only.csv](results/rq3/local_only.csv).
With `--all-sentences` it runs the same check on every original translation,
labelling the new ones with the classifier
([results/rq3/all_sentences_labels.csv](results/rq3/all_sentences_labels.csv)),
and writes
[results/rq3/local_only_all_sentences.csv](results/rq3/local_only_all_sentences.csv).
The findings are in [results/rq3/findings.md](results/rq3/findings.md).

## RQ2

RQ2 runs on all ten languages, over the test split.

**Masks.** `python3 -m rq2.masks` writes
[results/rq2/masks.csv](results/rq2/masks.csv). In every test sentence, for
each word group of `neighbor.words` (shared, near-cognate, local-only), one
random word of the group is replaced by `___`, and in a second copy a control
word is replaced instead. The control comes from the same sentence and from
another group (never a name or a number), within one character of the masked
word's length (two if needed, recorded in `tolerance`), and nearest in
position. Sentences with no such control are left out for that group. Each
draw is seeded with the project seed and the sentence's language, id and group,
so the file is reproducible. Masking one word rather than the whole group is
what makes controls possible: local-only words are most of a sentence in the
distant languages. It covers 75-98% of test sentences for shared words, 62-92%
for near-cognates and 91-99% for local-only words.

**Translation.** `python3 -m rq2.translate` translates every row with
`neighbor.translation`, the same model, prompt and decoding as RQ3, into
[results/rq2/masked.csv](results/rq2/masked.csv), resuming if interrupted;
`--pilot 10` does the first 10 sentences per language, and `--languages` takes
a share of the work. Each distinct masked sentence is translated once.
[rq2_translate_colab.ipynb](rq2_translate_colab.ipynb) runs it on Colab; the
full run took about 6 hours on an L4.

**Baseline.** The unmasked translations of the five RQ3 languages are
[results/original_translations.csv](results/original_translations.csv). Those
of the other five are
[results/rq2/baseline.csv](results/rq2/baseline.csv), from
`python3 -m rq3.translate --all-sentences --languages acehnese banjarese javanese madurese sundanese --out results/rq2/baseline.csv`.
They are kept apart because `rq3.local_only --all-sentences` reads RQ3's file
whole. `rq2.translate` translates any language missing from both files
unmasked as well (condition `unmasked`).

**Statistics.** The `masking` command of `neighbor.stats` (below) writes
[results/rq2/masking.csv](results/rq2/masking.csv), per language and pooled:

```
python3 -m neighbor.stats masking results/original_translations.csv results/rq2/baseline.csv results/rq2/masked.csv --out results/rq2/masking.csv
```

**Checks.** `python3 -m rq2.checks` (about 5 minutes) writes
[results/rq2/checks.csv](results/rq2/checks.csv): how often each condition's
translations copy the placeholder; the pooled effects with copies deleted, on
pairs where neither translation copies it, on pairs where neither word passes
verbatim into the unmasked translation, and for sentences with few (at most
two) or many shared words; and Spearman's rho over the ten languages between
each group's effect and baseline chrF++ or closeness.

**Figures.** `python3 -m rq2.figures` draws the pooled effect per group and
the shared-word effect against baseline chrF++ into
[results/rq2/figures/](results/rq2/figures/).

## Shared statistics

`neighbor.stats` holds the statistics the three RQs share. Its functions take
plain lists or arrays, and the random ones use the project seed, 6120. It
needs NumPy, and `pip install sacrebleu` for chrF++.

| Need | Function |
|---|---|
| RQ2: chrF++ drop from masking a group, against its matched control | `masking_effect`, or the `masking` command below |
| A paired bootstrap interval for a difference | `paired_bootstrap` (per-sentence scores), `corpus_bootstrap` (corpus metrics such as chrF++) |
| Any statistic, resampled within languages or by sentence | `bootstrap(statistic, n, strata=..., clusters=...)` |
| RQ1: does Indonesian's peak layer follow closeness? | `rank_correlation` (Spearman's rho, exact permutation p-value for ten languages), or the `correlation` command |
| Many tests at once | `holm` (Holm-Bonferroni adjusted p-values) |
| Proportions and counts (RQ3) | `wilson`, `paired_proportion_difference`, `mcnemar_exact`, `fisher_exact` |

Bootstrap intervals are 95% percentile intervals over 10,000 resamples. chrF++
is recomputed at corpus level on each resample, from per-sentence statistics
(Koehn, 2004), so it matches sacreBLEU's corpus score.

**RQ2.** For each language and word group, the command reports corpus chrF++
for the unmasked, masked and control translations. It also gives the drop from
masking the group, the drop from masking its control, and their difference
(the effect), each with an interval paired over sentences. The effect also
gets a p-value, Holm-adjusted over all languages and groups. A pooled row per
group resamples sentence ids, so each NusaX sentence moves with all its
languages.

```
python3 -m neighbor.stats masking results/original_translations.csv results/rq2/baseline.csv results/rq2/masked.csv --out results/rq2/masking.csv
```

It reads CSV files with columns `language`, `id` (the NusaX sentence id),
`condition` and `translation`:

- `unmasked`, or `original` as in
  [results/original_translations.csv](results/original_translations.csv),
  is the baseline;
- a masked translation has the group as its condition (`shared`,
  `near_cognate` or `local_only`);
- its control has the group plus `_control` (`shared_control`), one per
  sentence.

A sentence counts for a group when it has all three. The English references
come from NusaX.

**RQ1.** The command takes a CSV with one row per language and prints
Spearman's rho with a two-sided permutation p-value. The p-value is exact: it
checks all 3.6 million orderings of ten languages in about a second.

```
python3 -m neighbor.stats correlation results/rq1/peaks.csv --x closeness --y peak_layer
```

For an interval on rho that also reflects how uncertain each language's peak
layer is, use `bootstrap` with `strata` set to each word's language. Each
resample then draws words within each language, recomputes every peak, and
recomputes rho.

## Tests

```
python3 -m unittest discover tests
```
