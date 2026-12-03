# RQ3 findings

**Question.** When a sentence's sentiment flips in translation, is the cause
the local-only sentiment words, and does replacing them with their Indonesian
equivalents repair more flips than replacing them with English ones?

**Answer.** These words do cause many flips, but the hypothesis is not
supported. Both substitutions cut the flip rate, from 15.9% to 10.8%
(Indonesian) and 12.0% (English). Of the 122 original flips, the Indonesian
substitutes repair 58 and the English ones 56 (exact McNemar p = 0.86). The
model gets no more out of the Indonesian word than out of the English one.
Flips follow the loss of the sentiment word in translation, not the share of
local-only words in the sentence.

How the inputs, translations and flips are produced is described in the RQ3
section of the [main README](../../README.md).

## Setup in brief

- **Languages:** Minangkabau, Balinese, Ngaju, Toba Batak and Buginese (closest
  to Indonesian first).
- **Sentences:** 852 NusaX sentences, from all splits, that contain at least one
  clean word. A clean word is a local-only sentiment word that can be aligned
  to the Indonesian and English parallel text.
- **Versions:** three per sentence. The original, one with every clean word
  replaced by its Indonesian equivalent, and one with them replaced by their
  English equivalents.
- **Translation:** `google/gemma-4-E4B`, a five-shot prompt, greedy decoding.
- **Labelling:** `cardiffnlp/twitter-roberta-base-sentiment-latest`, which
  scores 0.864 accuracy on NusaX's English test references.
- **Flips (primary definition):** a sentence counts only if the classifier labels
  its human English reference correctly. That holds for 765 of the 852. A
  translation flips when its label differs from the gold label. The robustness
  check counts all 852 sentences and compares each translation's label with
  the reference's.

## Flip rates

Primary definition, flips out of the sentences counted:

| Language    | Sentences | Original     | Indonesian  | English     |
|-------------|----------:|-------------:|------------:|------------:|
| Minangkabau |       112 |   4.5% (5)   |   5.4% (6)  |   2.7% (3)  |
| Balinese    |       154 |  10.4% (16)  |   6.5% (10) |  10.4% (16) |
| Ngaju       |       164 |  14.6% (24)  |   9.8% (16) |  12.2% (20) |
| Toba Batak  |       185 |  10.3% (19)  |   6.5% (12) |   8.1% (15) |
| Buginese    |       150 |  38.7% (58)  |  26.0% (39) |  25.3% (38) |
| **All**     |   **765** | **15.9% (122)** | **10.8% (83)** | **12.0% (92)** |

Both substitutions lower the pooled flip rate, compared with the original
(exact McNemar on the same sentences):

- **Indonesian:** repairs 58 flips and breaks 19 sentences (p < 0.0001).
- **English:** repairs 56 and breaks 26 (p = 0.001).

The robustness definition gives 19.2%, 13.6% and 14.2% over all 852 sentences.

Buginese, the language furthest from Indonesian, flips most often by far.
Minangkabau, the closest, flips so rarely that it adds little to the
comparison.

## Indonesian against English

The test compares the two substitutions on the 122 sentences whose original
translation flipped. It uses only the sentences that exactly one substitution
repairs.

| Group       | Original flips | Repaired by Ind. | Repaired by Eng. | Only Ind. | Only Eng. | McNemar p |
|-------------|---------------:|-----------------:|-----------------:|----------:|----------:|----------:|
| Minangkabau |              5 |                1 |                3 |         0 |         2 |      0.50 |
| Balinese    |             16 |                8 |                5 |         3 |         0 |      0.25 |
| Ngaju       |             24 |               13 |               11 |         3 |         1 |      0.63 |
| Toba Batak  |             19 |               10 |               11 |         1 |         2 |      1.00 |
| Buginese    |             58 |               26 |               26 |        10 |        10 |      1.00 |
| **All**     |        **122** |           **58** |           **56** |    **17** |    **15** |  **0.86** |
| Negative    |             69 |               36 |               28 |        13 |         5 |     0.096 |
| Neutral     |             11 |                1 |                0 |         1 |         0 |      1.00 |
| Positive    |             42 |               21 |               28 |         3 |        10 |     0.092 |

- **Repair rates:** 47.5% for Indonesian, 45.9% for English. The difference is
  +1.6 points, with a 95% confidence interval of −7.4 to +10.7. So the data
  rule out a large Indonesian advantage but not a small one. Only 32 sentences
  are repaired by exactly one substitution.
- **Robustness definition:** 72 repairs for Indonesian and 71 for English out
  of 164. Exactly one substitution repairs 19 and 18 sentences (p = 1.0).
- **All 765 sentences:** the two substituted versions disagree on 53 sentences.
  22 flip only with the Indonesian substitute and 31 only with the English one
  (p = 0.27). Counting new flips, the Indonesian substitutes break 19 sentences
  that translated correctly and the English ones 26.
- **By label:** Indonesian repairs more negative flips (13 against 5) and
  English more positive ones (10 against 3). Each is p ≈ 0.09, one of nine
  subgroup tests, so treat this as a lead to check, not a finding.

## Where flips come from: lost words

A clean word is **carried** if one of its English equivalents from the lexicon
appears in the original translation, exactly or with an affix. A sentence is
**lost** if at least one of its clean words is not carried. The check matches
words only, so a correct synonym outside the lexicon counts as lost. Some
sentences labelled lost were translated faithfully.

Primary definition, original translations:

| Language    | Flipped when lost | Flipped when carried | Fisher p |
|-------------|------------------:|---------------------:|---------:|
| Minangkabau |    5/44 (11.4%)   |     0/68 (0.0%)      |    0.008 |
| Balinese    |   11/46 (23.9%)   |     5/108 (4.6%)     |   0.0008 |
| Ngaju       |   19/96 (19.8%)   |     5/68 (7.4%)      |    0.042 |
| Toba Batak  |   12/89 (13.5%)   |     7/96 (7.3%)      |     0.23 |
| Buginese    |  48/120 (40.0%)   |    10/30 (33.3%)     |     0.54 |
| **All**     | **95/395 (24.1%)** | **27/370 (7.3%)**   | **1.2 × 10⁻¹⁰** |

- **Pattern:** losing a sentiment word goes with flipping in all five
  languages. The difference is significant in Minangkabau, Balinese and Ngaju.
- **Buginese:** the model loses a clean word in 120 of 150 sentences. Its flips
  run high even when every word is carried.

## Local-only words in general

The lexicon has no entry for some common sentiment words, such as *enak*
('tasty'), so the lost-word check misses their local equivalents. RQ2's
labeler covers every word instead. It marks each word as shared with the
Indonesian sentence, near-cognate or local-only, leaving out names and numbers.

The check asks whether flipped sentences have a larger share of local-only
words. Languages differ widely in that share, from 43% in Minangkabau to 87%
in Buginese, so each sentence is compared only with others in its own
language. The test is a permutation test that shuffles flips within each
language.

Primary definition, original translations, mean share of local-only words:

| Language    | Flips   | Flipped | Not flipped | Difference |    p |
|-------------|--------:|--------:|------------:|-----------:|-----:|
| Minangkabau |   5/112 |   34.3% |       43.8% |    −9.4 pts | 0.13 |
| Balinese    |  16/154 |   70.8% |       67.1% |    +3.7 pts | 0.25 |
| Ngaju       |  24/164 |   76.2% |       72.5% |    +3.8 pts | 0.16 |
| Toba Batak  |  19/185 |   79.7% |       83.2% |    −3.5 pts | 0.16 |
| Buginese    |  58/150 |   88.5% |       86.3% |    +2.2 pts | 0.11 |
| **All**     | **122/765** |     |             | **+1.1 pts** | **0.31** |

The "All" difference is a weighted average of the within-language
differences, weighting languages by their counts of flipped and unflipped
sentences.

- **No link.** Flipped sentences don't have more local-only words than
  unflipped sentences in the same language. The robustness definition agrees
  (+0.9 points, p = 0.37).
- **Sentences whose clean words were all carried.** If other local-only words
  caused flips, these 27 flips are where it should show. Instead, flipped
  sentences have slightly *fewer* local-only words (−3.9 points, p = 0.08).
- **Reading.** Flips follow the loss of the sentiment word itself (previous
  section), not how much of the sentence is local-only.
- **Limits.** Most local-only words carry no sentiment, so the share is a
  blunt measure. The test covers only the clean sample, in which every
  sentence already has a local-only sentiment word. Sentences whose sentiment
  words the lexicon misses entirely are not in it. Testing those would need
  original translations of every sentence, not just the clean sample.

## Caveats

- **Untranslated words:** a translation could leave a clean word untranslated,
  which an English classifier cannot read. This happened in 2 of 852 original
  translations and none of the Indonesian ones. So the Indonesian substitutes
  are not flipping because the model copies them into the output.
- **Hit the token limit:** 47 of the 2,556 translations reached the 256-token
  limit without ending the line, 37 of them Buginese. They are kept and
  labelled as generated.
- **Unreviewed substitutions:** 13% of sentences have a substitution flagged
  for review in [substitutions.csv](substitutions.csv). They are included, and
  the flags have not yet been reviewed.
- **Fixed setup:** one shot set (seed 6120), one translation model and one
  classifier. The result has not been tested against a different choice of
  any of them.

## Files and reproduction

- **Flip rates and repairs:** `python3 -m rq3.analyze` labels every translation
  and writes [translation_labels.csv](translation_labels.csv),
  [flip_rates.csv](flip_rates.csv) and [repairs.csv](repairs.csv). Every table
  and count above comes from those files, except the local-only table.
- **Local-only words:** `python3 -m rq3.local_only` reads
  translation_labels.csv and writes [local_only.csv](local_only.csv), with both
  flip definitions and both samples. It uses 10,000 permutations with a fixed
  seed.
- **Statistics not written by the script:** the confidence interval, the
  comparison over all 765 sentences, the per-language Fisher tests and the
  McNemar tests against the original. All are computed from
  translation_labels.csv:
  - the confidence interval is a Wald interval for a difference of paired
    proportions;
  - the Fisher tests are two-sided exact tests;
  - the McNemar tests against the original pair the repaired and broken
    counts in repairs.csv.
