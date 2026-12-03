# RQ3 findings

**Question.** When a sentence's sentiment flips in translation, is the cause
the local-only sentiment words, and does replacing them with their Indonesian
equivalents repair more flips than replacing them with English ones?

**Answer.** These words do cause many flips, but the hypothesis is not
supported. Both substitutions cut the flip rate, from 15.8% to 10.8%
(Indonesian) and 11.7% (English). Of the 120 original flips, the Indonesian
substitutes repair 57 and the English ones 56 (exact McNemar p = 1.0). The
model gets no more out of the Indonesian word than out of the English one.
Beyond the lexicon, flips also go with local-only words in general. Across
every sentence of the five languages, flipped sentences have slightly more
local-only words than unflipped ones (+3.2 points, p < 0.001). Most flips are
in sentences the substitution experiment cannot reach.

How the inputs, translations and flips are produced is described in the RQ3
section of the [main README](../../README.md).

## Setup in brief

- **Languages:** Minangkabau, Balinese, Ngaju, Toba Batak and Buginese (closest
  to Indonesian first).
- **Sentences:** 852 NusaX sentences, from all splits, that contain at least one
  clean word. A clean word is a local-only sentiment word that can be aligned
  to the Indonesian and English parallel text. After a review of the
  substitutions by hand, 9 were dropped (see Caveats), leaving 843.
- **Versions:** three per sentence. The original, one with every clean word
  replaced by its Indonesian equivalent, and one with them replaced by their
  English equivalents.
- **Translation:** `google/gemma-4-E4B`, a five-shot prompt, greedy decoding.
- **Labelling:** `cardiffnlp/twitter-roberta-base-sentiment-latest`, which
  scores 0.864 accuracy on NusaX's English test references.
- **Flips (primary definition):** a sentence counts only if the classifier labels
  its human English reference correctly. That holds for 759 of the 843. A
  translation flips when its label differs from the gold label. The robustness
  check counts all 843 sentences and compares each translation's label with
  the reference's.

## Flip rates

Primary definition, flips out of the sentences counted:

| Language    | Sentences | Original     | Indonesian  | English     |
|-------------|----------:|-------------:|------------:|------------:|
| Minangkabau |       112 |   4.5% (5)   |   5.4% (6)  |   2.7% (3)  |
| Balinese    |       153 |  10.5% (16)  |   6.5% (10) |   9.8% (15) |
| Ngaju       |       162 |  14.2% (23)  |   9.3% (15) |  11.7% (19) |
| Toba Batak  |       184 |  10.3% (19)  |   6.5% (12) |   8.2% (15) |
| Buginese    |       148 |  38.5% (57)  |  26.4% (39) |  25.0% (37) |
| **All**     |   **759** | **15.8% (120)** | **10.8% (82)** | **11.7% (89)** |

![Flip rates per language for the original sentences and with Indonesian or
English substitutes, with 95% Wilson intervals](flip_rates.png)

The same rates as a figure, with a 95% Wilson interval on each bar
([PDF for the paper](flip_rates.pdf)). The intervals are per bar. The
Indonesian-English comparison is paired, and is tested below.

Both substitutions lower the pooled flip rate, compared with the original
(exact McNemar on the same sentences):

- **Indonesian:** repairs 57 flips and breaks 19 sentences (p < 0.001).
- **English:** repairs 56 and breaks 25 (p < 0.001).

The robustness definition gives 19.1%, 13.3% and 14.0% over all 843 sentences.

Buginese, the language furthest from Indonesian, flips most often by far.
Minangkabau, the closest, flips so rarely that it adds little to the
comparison.

## Indonesian against English

The test compares the two substitutions on the 120 sentences whose original
translation flipped. It uses only the sentences that exactly one substitution
repairs.

| Group       | Original flips | Repaired by Ind. | Repaired by Eng. | Only Ind. | Only Eng. | McNemar p |
|-------------|---------------:|-----------------:|-----------------:|----------:|----------:|----------:|
| Minangkabau |              5 |                1 |                3 |         0 |         2 |      0.50 |
| Balinese    |             16 |                8 |                5 |         3 |         0 |      0.25 |
| Ngaju       |             23 |               13 |               11 |         3 |         1 |      0.63 |
| Toba Batak  |             19 |               10 |               11 |         1 |         2 |      1.00 |
| Buginese    |             57 |               25 |               26 |         9 |        10 |      1.00 |
| **All**     |        **120** |           **57** |           **56** |    **16** |    **15** |  **1.00** |
| Negative    |             68 |               36 |               28 |        13 |         5 |     0.096 |
| Neutral     |             10 |                0 |                0 |         0 |         0 |      1.00 |
| Positive    |             42 |               21 |               28 |         3 |        10 |     0.092 |

- **Repair rates:** 47.5% for Indonesian, 46.7% for English. The difference is
  +0.8 points, with a 95% confidence interval of −8.3 to +9.9. So the data
  rule out a large Indonesian advantage but not a small one. Only 31 sentences
  are repaired by exactly one substitution.
- **Robustness definition:** 71 repairs for Indonesian and 70 for English out
  of 161. Exactly one substitution repairs 18 and 17 sentences (p = 1.0).
- **All 759 sentences:** the two substituted versions disagree on 51 sentences.
  22 flip only with the Indonesian substitute and 29 only with the English one
  (p = 0.40). Counting new flips, the Indonesian substitutes break 19 sentences
  that translated correctly and the English ones 25.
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
| Balinese    |   11/46 (23.9%)   |     5/107 (4.7%)     |   0.0009 |
| Ngaju       |   18/94 (19.1%)   |     5/68 (7.4%)      |    0.040 |
| Toba Batak  |   12/89 (13.5%)   |     7/95 (7.4%)      |     0.23 |
| Buginese    |  48/119 (40.3%)   |     9/29 (31.0%)     |     0.40 |
| **All**     | **94/392 (24.0%)** | **26/367 (7.1%)**   | **8.2 × 10⁻¹¹** |

- **Pattern:** losing a sentiment word goes with flipping in all five
  languages. The difference is significant in Minangkabau, Balinese and Ngaju.
- **Buginese:** the model loses a clean word in 119 of 148 sentences. Its flips
  run high even when every word is carried.

## Local-only words in general

The lexicon has no entry for some common sentiment words, such as *enak*
('tasty'), so the lost-word check misses their local equivalents. RQ2's
labeler covers every word instead. It marks each word as shared with the
Indonesian sentence, near-cognate or local-only, leaving out names and numbers.

The check asks whether flipped sentences have a larger share of local-only
words. Each sentence is compared only with others of the same language and
gold label, because:
- the share differs widely by language, from 39% in Minangkabau to 85%
  in Buginese;
- neutral sentences flip more often than the others.

The test is a permutation test that shuffles flips within each language and
label, 10,000 times. Its smallest possible p-value is 0.0001, written below as
p < 0.001.

The main sample is every sentence of the five languages, except the five
prompt examples, translated in its original form. The primary definition
counts 4,201 of them. This sample uses only original translations, so it keeps
the 9 sentences dropped after the substitution review.

| Language    | Flips   | Flipped | Not flipped | Difference |      p |
|-------------|--------:|--------:|------------:|-----------:|-------:|
| Minangkabau |  65/846 |   39.0% |       38.5% |   −0.5 pts |   0.78 |
| Balinese    |  88/845 |   69.1% |       63.7% |   +5.5 pts |  0.002 |
| Ngaju       | 180/820 |   74.1% |       69.2% |   +5.2 pts | < 0.001 |
| Toba Batak  | 115/845 |   80.6% |       80.8% |   +1.1 pts |   0.37 |
| Buginese    | 303/845 |   87.0% |       83.9% |   +3.1 pts | < 0.001 |
| **All**     | **751/4,201** |   |             | **+3.2 pts** | **< 0.001** |

"Flipped" and "Not flipped" are plain mean shares. The difference compares
sentences of the same gold label, so it can differ from the gap between them
(Toba Batak). The "All" difference averages the per-stratum differences,
weighting each stratum by its counts of flipped and unflipped sentences.

- **Flips go with local-only words.** Flipped sentences have 3.2 points more
  local-only words than unflipped sentences of the same language and label.
  The difference is clear in Balinese, Ngaju and Buginese, but not in
  Minangkabau or Toba Batak.
- **Also beyond the lexicon.** Outside the clean sample, in the 3,436 sentences
  the lexicon checks never see, the difference is +3.7 points (p < 0.001).
- **Not explained by length.** Shorter sentences flip more often, so the test
  was repeated holding length fixed too, with sentences split into thirds by
  word count within each language. The result is +3.1 points (p < 0.001), or
  +3.6 outside the clean sample.
- **Robustness definition:** +2.8 points over all sentences and +3.2 outside
  the clean sample (both p < 0.001).
- **Most flips are out of the substitutions' reach.** 629 of the 751 flips are
  in sentences with no clean word, which the substitution experiment cannot
  test. Their flip rate is 18.3%, against 15.9% in sentences with one.
- **No link within the clean sample** (+1.0 points, p = 0.42), nor among the
  sentences whose clean words were all carried (−3.0 points, p = 0.29). There,
  every sentence has a local-only sentiment word. Whether that word survives
  translation matters far more than the rest of the sentence (24.0% against
  7.1%, previous section).
- **Reading.** Sentiment errors do concentrate in sentences with more
  local-only words, beyond the words the lexicon covers, but the difference is
  small. The test cannot say whether the cause is local-only *sentiment* words
  or translation getting worse in general as fewer words are shared with
  Indonesian, which is RQ2's question. It is also a comparison, not an
  intervention: unlike the substitutions, it changes nothing in the input.

## Caveats

- **Reviewed substitutions:** every sentence with a flagged substitution (112)
  was reviewed by hand, along with every substitute matched through an affix.
  - **Dropped (9):** a substitute was not an equivalent of its local word,
    such as English "kinda" matched as an affixed form of "kind" (4
    sentences), or the clean word carried no sentiment in that sentence.
  - **Kept with a note (8):** these have weaker substitutes, such as
    "horrible" for "bad", where the English word is stronger.
  - **Effect:** the drops change the comparison from 58 against 56 repairs to
    57 against 56.
  - **Record:** decisions and reasons are in
    [substitution_review.csv](substitution_review.csv).
- **Non-sentiment clean words:** the polarity rule lets through a few words
  that carry no sentiment in context, such as *hal* ('thing') in Buginese
  sentence 477. These have not been checked systematically.
- **Untranslated words:** a translation could leave a clean word untranslated,
  which an English classifier cannot read. This happened in 2 of 843 original
  translations and none of the Indonesian ones. So the Indonesian substitutes
  are not flipping because the model copies them into the output.
- **Hit the token limit:** 46 of the 2,529 translations analysed reached the
  256-token limit without ending the line, 37 of them Buginese. Among the
  original translations of every sentence, 77 of 4,885 did, 64 of them
  Buginese. They are kept and labelled as generated.
- **Fixed setup:** one shot set (seed 6120), one translation model and one
  classifier. The result has not been tested against a different choice of
  any of them.

## Files and reproduction

- **Flip rates and repairs:** `python3 -m rq3.analyze` labels every translation
  and writes [translation_labels.csv](translation_labels.csv),
  [flip_rates.csv](flip_rates.csv) and [repairs.csv](repairs.csv). Every table
  and count above comes from those files, except in the local-only section.
  - Sentences dropped in the review (`rq3.review` reads
    substitution_review.csv) are labelled like the others and marked in
    translation_labels.csv's `dropped` column. They are left out of every
    count.
- **Figure:** `python3 -m rq3.figure` (needs matplotlib) draws
  [flip_rates.pdf](flip_rates.pdf) and [flip_rates.png](flip_rates.png) from
  flip_rates.csv.
- **Local-only words, clean sample:** `python3 -m rq3.local_only` reads
  translation_labels.csv and writes [local_only.csv](local_only.csv).
- **Local-only words, every sentence:**
  - `python3 -m rq3.translate --all-sentences` writes
    [original_translations.csv](../original_translations.csv), copying the
    852 original translations above.
  - `python3 -m rq3.local_only --all-sentences` labels the rest into
    [all_sentences_labels.csv](all_sentences_labels.csv) and writes
    [local_only_all_sentences.csv](local_only_all_sentences.csv), including
    the length check.
  - Both comparisons use both flip definitions, 10,000 permutations and a
    fixed seed.
- **Statistics not written by the script:** the confidence interval, the
  comparison over all 759 sentences, the per-language Fisher tests and the
  McNemar tests against the original. All are computed from
  translation_labels.csv, leaving out dropped sentences:
  - the confidence interval is a Wald interval for a difference of paired
    proportions;
  - the Fisher tests are two-sided exact tests;
  - the McNemar tests against the original pair the repaired and broken
    counts in repairs.csv.
