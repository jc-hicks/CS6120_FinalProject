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

## RQ3 sentiment classifier

`neighbor.sentiment` wraps the English classifier that labels RQ3's
translations, `cardiffnlp/twitter-roberta-base-sentiment-latest`, pinned to one
commit. It needs `pip install torch transformers`, and downloads the model
(about 500 MB) on first use.

```
python3 -m rq3.validate_classifier
```

scores it against the gold labels of NusaX's human English references and
writes the scores and per-sentence predictions to [results/rq3/](results/rq3/).

## Tests

```
python3 -m unittest discover tests
```
