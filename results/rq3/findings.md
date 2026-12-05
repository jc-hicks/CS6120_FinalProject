# RQ3 findings

**Question.** When a sentence's sentiment flips in translation, is the cause
the local-only sentiment words, and does replacing them with their Indonesian
equivalents repair more flips than replacing them with English ones?

**Answer.** These words do cause many flips, but the hypothesis is not
supported. Both substitutions cut the flip rate, from 15.5% to 9.3%
(Indonesian) and 10.7% (English). Of the 106 original flips, the Indonesian
substitutes repair 56 and the English ones 52 (exact McNemar p = 0.57). The
model gets no more out of the Indonesian word than out of the English one. A
second model, Qwen3-4B-Base, gives the same answer: it flips twice as often,
but Indonesian and English repair about equally (116 against 105 of 211
flips, p = 0.14).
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
  to the Indonesian and English parallel text. Two reviews by hand, of the
  substitutions and of whether each clean word carries sentiment where it is
  used, dropped 107 (see Caveats), leaving 745.
- **Versions:** three per sentence. The original, one with every clean word
  replaced by its Indonesian equivalent, and one with them replaced by their
  English equivalents.
- **Translation:** `google/gemma-4-E4B`, a five-shot prompt, greedy decoding.
  The second model, `Qwen/Qwen3-4B-Base`, gets the same prompt and decoding.
- **Labelling:** `cardiffnlp/twitter-roberta-base-sentiment-latest`, which
  scores 0.864 accuracy on NusaX's English test references.
- **Flips (primary definition):** a sentence counts only if the classifier labels
  its human English reference correctly. That holds for 685 of the 745. A
  translation flips when its label differs from the gold label. The robustness
  check counts all 745 sentences and compares each translation's label with
  the reference's.

## Flip rates

Primary definition, flips out of the sentences counted:

| Language    | Sentences | Original     | Indonesian  | English     |
|-------------|----------:|-------------:|------------:|------------:|
| Minangkabau |        93 |   3.2% (3)   |   3.2% (3)  |   2.2% (2)  |
| Balinese    |       141 |  10.6% (15)  |   5.7% (8)  |   9.2% (13) |
| Ngaju       |       157 |  13.4% (21)  |   8.3% (13) |  10.8% (17) |
| Toba Batak  |       163 |   9.8% (16)  |   4.9% (8)  |   6.7% (11) |
| Buginese    |       131 |  38.9% (51)  |  24.4% (32) |  22.9% (30) |
| **All**     |   **685** | **15.5% (106)** | **9.3% (64)** | **10.7% (73)** |

![Flip rates per language for the original sentences and with Indonesian or
English substitutes, with 95% Wilson intervals](flip_rates.png)

The same rates as a figure, with a 95% Wilson interval on each bar
([PDF for the paper](flip_rates.pdf)). The intervals are per bar. The
Indonesian-English comparison is paired, and is tested below.

Both substitutions lower the pooled flip rate, compared with the original
(exact McNemar on the same sentences):

- **Indonesian:** repairs 56 flips and breaks 14 sentences (p < 0.001).
- **English:** repairs 52 and breaks 19 (p < 0.001).

The robustness definition gives 18.4%, 11.7% and 12.6% over all 745 sentences.

Buginese, the language furthest from Indonesian, flips most often by far.
Minangkabau, the closest, flips so rarely that it adds little to the
comparison.

## Indonesian against English

The test compares the two substitutions on the 106 sentences whose original
translation flipped. It uses only the sentences that exactly one substitution
repairs.

| Group       | Original flips | Repaired by Ind. | Repaired by Eng. | Only Ind. | Only Eng. | McNemar p |
|-------------|---------------:|-----------------:|-----------------:|----------:|----------:|----------:|
| Minangkabau |              3 |                1 |                2 |         0 |         1 |      1.00 |
| Balinese    |             15 |                8 |                5 |         3 |         0 |      0.25 |
| Ngaju       |             21 |               13 |               11 |         3 |         1 |      0.63 |
| Toba Batak  |             16 |               10 |               10 |         1 |         1 |      1.00 |
| Buginese    |             51 |               24 |               24 |         9 |         9 |      1.00 |
| **All**     |        **106** |           **56** |           **52** |    **16** |    **12** |  **0.57** |
| Negative    |             62 |               35 |               26 |        13 |         4 |     0.049 |
| Neutral     |              6 |                0 |                0 |         0 |         0 |      1.00 |
| Positive    |             38 |               21 |               26 |         3 |         8 |      0.23 |

- **Repair rates:** 52.8% for Indonesian, 49.1% for English. The difference is
  +3.8 points, with a 95% confidence interval of −6.0 to +13.5. The interval
  is wide: it allows anything from a small English advantage to a sizeable
  Indonesian one. Only 28 sentences are repaired by exactly one substitution.
- **Robustness definition:** 67 repairs for Indonesian and 64 for English out
  of 137. Exactly one substitution repairs 17 and 14 sentences (p = 0.72).
- **All 685 sentences:** the two substituted versions disagree on 45 sentences.
  18 flip only with the Indonesian substitute and 27 only with the English one
  (p = 0.23). Counting new flips, the Indonesian substitutes break 14 sentences
  that translated correctly and the English ones 19.
- **By label:** Indonesian repairs more negative flips (13 against 4,
  p = 0.049; 14 against 4 under the robustness definition, p = 0.031) and
  English more positive ones (8 against 3, p = 0.23). The negative result is
  one of the nine tests in the table and is not corrected for them; a
  Bonferroni correction puts it at 0.44. Treat it as a lead to check, not a
  finding.

## Where flips come from: lost words

A clean word is **carried** if one of its English equivalents from the lexicon
appears in the original translation, exactly or with an affix. A sentence is
**lost** if at least one of its clean words is not carried. The check matches
words only, so a correct synonym outside the lexicon counts as lost. Some
sentences labelled lost were translated faithfully. Clean words that the
sentiment-word review found carry no sentiment are left out of the check.

Primary definition, original translations:

| Language    | Flipped when lost | Flipped when carried | Fisher p |
|-------------|------------------:|---------------------:|---------:|
| Minangkabau |    2/35 (5.7%)    |     1/58 (1.7%)      |     0.55 |
| Balinese    |   11/44 (25.0%)   |     4/97 (4.1%)      |   0.0005 |
| Ngaju       |   17/90 (18.9%)   |     4/67 (6.0%)      |    0.019 |
| Toba Batak  |   12/81 (14.8%)   |     4/82 (4.9%)      |    0.038 |
| Buginese    |  44/105 (41.9%)   |     7/26 (26.9%)     |     0.18 |
| **All**     | **86/355 (24.2%)** | **20/330 (6.1%)**   | **1.8 × 10⁻¹¹** |

- **Pattern:** losing a sentiment word goes with flipping in all five
  languages. The difference is significant in Balinese, Ngaju and Toba Batak.
  Minangkabau has only 3 flips.
- **Buginese:** the model loses a clean word in 105 of 131 sentences. Its flips
  run high even when every word is carried.

## Second model: Qwen3-4B-Base

The proposal feedback suggested evaluating other off-the-shelf LLMs, so every
translation was repeated with Qwen3-4B-Base. It is a base model of similar size
to Gemma 4 E4B with a standard transformer architecture, and it runs on a
24 GB Mac. It was chosen over Qwen2.5-3B, which translated worse in a pilot
of 300 translations. The sentences, prompt, decoding, classifier and reviews
are the same, so only the model changes.

**It translates worse.** Corpus chrF++ of the original translations against
the English references:

| Model       | Minangkabau | Balinese | Ngaju | Toba Batak | Buginese |    All |
|-------------|------------:|---------:|------:|-----------:|---------:|-------:|
| Gemma 4 E4B |        44.5 |     40.3 |  32.6 |       34.8 |     22.7 |   34.5 |
| Qwen3-4B    |        38.0 |     30.9 |  26.7 |       19.3 |     15.9 |   24.7 |

324 of its 2,235 translations reached the 256-token limit without ending the
line, often by repeating a sentence: 138 in Toba Batak and 130 in Buginese,
against 39 in all for Gemma. Its results for those two languages are the
noisiest.

**Flip rates**, primary definition (685 sentences counted, as for Gemma):

| Language    | Original     | Indonesian  | English     |
|-------------|-------------:|------------:|------------:|
| Minangkabau |  10.8% (10)  |   6.5% (6)  |   6.5% (6)  |
| Balinese    |  24.8% (35)  |  19.1% (27) |  17.0% (24) |
| Ngaju       |  28.7% (45)  |  16.6% (26) |  21.7% (34) |
| Toba Batak  |  38.0% (62)  |  19.6% (32) |  21.5% (35) |
| Buginese    |  45.0% (59)  |  32.1% (42) |  29.0% (38) |
| **All**     | **30.8% (211)** | **19.4% (133)** | **20.0% (137)** |

![Flip rates per language for both models, side by side on one scale, with
95% Wilson intervals](flip_rates_models.png)

Both models on one scale ([PDF for the paper](flip_rates_models.pdf), two
columns wide). Qwen flips more in every language, but the Indonesian and
English bars stay close in both.

**The same three results hold:**

- **Both substitutions cut flips.** The Indonesian substitutes repair 116
  flips and break 38 sentences, the English ones repair 105 and break 31
  (both p < 0.001 against the original).
- **Indonesian does not beat English.** Of the 211 original flips, exactly
  one substitution repairs 45: Indonesian 28 and English 17 (p = 0.14). The
  difference in repair rates is +5.2 points (95% CI −1.0 to +11.4). The
  robustness definition gives 30 against 18 (p = 0.11). Among the sentences
  whose three translations all ended within the token limit, it is 17
  against 10 (p = 0.25).
- **Flips concentrate where a word is lost:** 40.4% (184/456) against 11.8%
  (27/229), p < 0.001. The difference is significant in every language but
  Minangkabau (p = 0.10).

**Both models lean slightly toward Indonesian** (16 against 12, and 28
against 17), but neither is significant. Two of Gemma's leads are weaker
here. Negative sentences give 16 against 9 (p = 0.23; Gemma: 13 against 4,
p = 0.049). Ngaju gives 10 against 3 (p = 0.09). The model also left a clean
word untranslated in 6 original and 2 Indonesian translations.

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
the sentences dropped in both reviews. The 96 dropped in the sentiment-word
review have no local-only sentiment word, so they count as outside the clean
sample below.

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
- **Also beyond the lexicon.** Outside the clean sample, in the 3,508 sentences
  the lexicon checks never see, the difference is +3.5 points (p < 0.001).
- **Not explained by length.** Shorter sentences flip more often, so the test
  was repeated holding length fixed too, with sentences split into thirds by
  word count within each language. The result is +3.1 points (p < 0.001), or
  +3.4 outside the clean sample.
- **Robustness definition:** +2.8 points over all sentences and +2.9 outside
  the clean sample (both p < 0.001).
- **Most flips are out of the substitutions' reach.** 641 of the 751 flips are
  in sentences with no clean word, which the substitution experiment cannot
  test. Their flip rate is 18.3%, against 15.9% in sentences with one.
- **Weaker within the clean sample:** +1.5 points (p = 0.23). The robustness
  definition gives +2.2 points (p = 0.045). Among the sentences whose clean
  words were all carried there is no difference (−2.5 points, p = 0.39). In
  the clean sample every sentence has a local-only sentiment word. Whether
  that word survives translation matters far more than the rest of the
  sentence (24.2% against 6.1%, previous section).
- **Reading.** Sentiment errors do concentrate in sentences with more
  local-only words, beyond the words the lexicon covers, but the difference is
  small. The test cannot say whether the cause is local-only *sentiment* words
  or translation getting worse in general as fewer words are shared with
  Indonesian, which is RQ2's question. It is also a comparison, not an
  intervention: unlike the substitutions, it changes nothing in the input.

## Caveats

- **Reviewed substitutions:** every sentence with a flagged substitution (112)
  was reviewed by hand, along with every substitute matched through an affix.
  The sentiment-word review (next) found two more errors.
  - **Dropped (11):** a substitute was not an equivalent of its local word,
    such as English "kinda" matched as an affixed form of "kind" (4
    sentences) or "horror", from "horror movie", for "afraid" (2), or the
    clean word carried no sentiment in that sentence.
  - **Kept with a note (12):** these have weaker substitutes, such as
    "horrible" for "bad", where the English word is stronger, or "well",
    taken from "as well", for "good".
  - **Effect:** the first 9 drops changed the comparison from 58 against 56
    repairs to 57 against 56.
  - **Record:** decisions and reasons are in
    [substitution_review.csv](substitution_review.csv).
- **Non-sentiment clean words:** the polarity rule takes a word's polarity from
  any of its Indonesian headwords, so some clean words carry no sentiment
  where they are used. Every headword in the clean sample was read in context.
  117 uses of 28 headwords carry no sentiment there. Examples are *terima
  kasih* closing a notice ("Thank you."), *percaya* ('believe'), *hal*
  ('things') and literal senses ("empty seat"). Some, such as *ingin* ('want'),
  are on the exclusion list but got in through another headword of the same
  local word.
  - **Dropped (96):** sentences whose clean words are all of this kind.
  - **Kept (14):** sentences that also have a clean word with sentiment. The
    other words are left out of the lost-word check.
  - **Kept as sentiment, a judgment call:** *semoga* ('hope'), bad events in
    neutral news-style sentences ("lost phone", "2 injured") and "unpleasantly
    surprised".
  - **Effect:** with the two substitution drops it found, the comparison
    moves from 57 against 56 repairs of 120 (p = 1.0) to 56 against 52 of 106
    (p = 0.57). The conclusion is unchanged.
  - **Record:** one row per word, with its reason, in
    [sentiment_review.csv](sentiment_review.csv).
- **Untranslated words:** a translation could leave a clean word untranslated,
  which an English classifier cannot read. This happened in none of the 745
  original or Indonesian translations. The two cases found before the
  sentiment-word review were in sentences it dropped. So the Indonesian
  substitutes are not flipping because the model copies them into the output.
- **Hit the token limit:** 39 of the 2,235 translations analysed reached the
  256-token limit without ending the line, 33 of them Buginese. Among the
  original translations of every sentence, 77 of 4,885 did, 64 of them
  Buginese. They are kept and labelled as generated.
- **Fixed setup:** one shot set (seed 6120) and one classifier. Two
  translation models: the second, Qwen3-4B-Base, translates these languages
  worse and often runs to the token limit in Toba Batak and Buginese (see
  Second model). The local-only checks use Gemma's translations only.

## Files and reproduction

- **Flip rates and repairs:** `python3 -m rq3.analyze` labels every translation
  and writes [translation_labels.csv](translation_labels.csv),
  [flip_rates.csv](flip_rates.csv), [repairs.csv](repairs.csv) and
  [statistics.csv](statistics.csv). Every table and count above comes from
  those files, except in the local-only section.
  - Sentences dropped in either review (`rq3.review` reads
    substitution_review.csv and sentiment_review.csv) are labelled like the
    others and marked in translation_labels.csv's `dropped` column. They are
    left out of every count.
- **Second model:** `python3 -m rq3.translate --model qwen3-4b` writes
  [qwen3-4b/translations.csv](qwen3-4b/translations.csv) (33 minutes on an
  M5 Pro). `python3 -m rq3.analyze --model qwen3-4b` and `python3 -m
  rq3.figure --model qwen3-4b` write the same files as for Gemma into
  [qwen3-4b/](qwen3-4b/). repairs.csv's "all stopped" rows give the check
  without runaway translations, and statistics.csv gives chrF++ per language.
- **Both models:** `python3 -m rq3.figure --combined` draws
  [flip_rates_models.pdf](flip_rates_models.pdf) and its PNG: the two models
  side by side on one axis, two columns wide.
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
- **Other tests:** statistics.csv holds the tests not in repairs.csv, from
  the shared statistics in `neighbor/stats.py`:
  - the confidence interval on the difference in repair rates, a Wald
    interval for a difference of paired proportions;
  - the exact McNemar tests of each substitution against the original, and
    of the two against each other over all 685 sentences;
  - the two-sided exact Fisher tests of lost against carried, per language.
