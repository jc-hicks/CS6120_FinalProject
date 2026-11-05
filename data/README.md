# Data

`nusax/` is an unmodified copy of the `datasets/` folder of
[IndoNLP/nusax](https://github.com/IndoNLP/nusax) at commit
`75b0be5d982348332509f296e10d9bf9cb66d60f`. Don't edit these files. All cleaning
happens in [`neighbor/data.py`](../neighbor/data.py).

NusaX is licensed under CC BY-SA 4.0 ([`nusax/LICENSE`](nusax/LICENSE)). Cite
Winata et al., "NusaX: Multilingual Parallel Sentiment Dataset for 10 Indonesian
Local Languages", EACL 2023, https://aclanthology.org/2023.eacl-main.57.

## Layout

| Path | Contents |
| --- | --- |
| `mt/{train,valid,test}.csv` | The 12 languages side by side, with a per-split row number but no sentence id |
| `sentiment/<language>/{train,valid,test}.csv` | `id`, `text`, `label` for one language |
| `lexicon/<language>.csv` | Indonesian headword and its translations, with no polarity column |

## Problems in the source data

The loader handles all of these. `load_sentences(drop_flagged=False)` shows the
flagged cells, and `neighbor.data.FLAGGED` lists each one with its reason.

Sentence cells dropped, out of 1,000 sentences per language:

| Language | Ids | Problem |
| --- | --- | --- |
| Ngaju | 100-121; 2, 4, 6, 7, 9, 10, 11, 13, 14, 20 | Translation of a different sentence |
| English | 136, 169, 178, 363 | Annotator note in Indonesian ("the translation in the Translation sheet is correct...") |
| English | 190, 300, 302, 303, 304, 316, 392 | Fragment such as `"...romantic spot..."` |
| Banjarese | 190, 256 | Truncated; garbled and different in the MT and sentiment files |
| Toba Batak | 203 | Truncated |
| Balinese | 736 | Truncated |
| Sundanese | 778 | Literal `#ERROR!` |
| Buginese | 270 | Literal `#ERROR!` |

These were found with a word-count ratio and a character n-gram comparison
against the Indonesian parallel, followed by reading the hits. Translations that
are wrong but of similar length and spelling would not have been caught. Three
English cells that begin or end with `...` but are mostly complete (306, 308,
341) were kept.

Other cleaning:

- **Whitespace:** sentences contain newlines and double spaces, which are
  collapsed.
- **Lexicon cells:** glosses, notes, and several forms in one cell are cleaned up.
  See `_clean_lexicon_cell`.
- **Madurese lexicon:** forms use diacritics, but all corpus sentences are ASCII,
  so forms are folded to ASCII.

## Reading the CSVs without the loader

Use `keep_default_na=False` in pandas. Otherwise a cell holding a real word such
as Minangkabau `nan` or Toba Batak `na` can become a missing value.
