import pandas as pd
from eda.constants import IND, ENG, LANGS
from eda.data_utils import load_lexicon
from neighbor.data import load_lexicon as load_clean_lexicon
from neighbor.words import GROUPS, LABELS, NEAR_COGNATE, label_sentence


"""Cleaning - Lowercase, remove simple punctuation, split into words."""
def clean_words(sentence):
    for ch in ".,!?;:\"()":
        sentence = sentence.replace(ch, " ")
    return sentence.lower().split()

"""Check Fraction of words in the local sentence that also appear in the Indonesian one."""
def word_share(local_sentence, indonesian_sentence):
    local_words = clean_words(local_sentence)
    indo_words = set(clean_words(indonesian_sentence))
    if not local_words:
        return None
    shared = [w for w in local_words if w in indo_words]
    return len(shared) / len(local_words)

"""Check Words shared Similarity - Average word share with Indonesian across all sentence pairs."""
def closeness(sentences, lang_name):
    pairs = sentences[[lang_name, IND]].dropna()
    shares = [word_share(l, i) for l, i in zip(pairs[lang_name], pairs[IND])]
    shares = [s for s in shares if s is not None]
    return sum(shares) / len(shares), len(shares)

"""return True if the local word is spelled exactly like the Indonesian word."""
def same_spelling(local_word, indo_word):
    return str(local_word).lower().strip() == str(indo_word).lower().strip()

"""Check if only one word & not a phrase"""
def is_single_word(word):
    return len(str(word).split()) == 1

"""Count lexicon entries, % same spelling, and usable words for one language."""
def lexicon_stats(lang_name):
    lex = load_lexicon(lang_name)
    lex["same"] = [same_spelling(l, i) for l, i in zip(lex["local"], lex["indonesian"])]
    lex["single"] = [is_single_word(l) and is_single_word(i)
                     for l, i in zip(lex["local"], lex["indonesian"])]
    usable = lex[(~lex["same"]) & lex["single"]]
    stats = {
        "lexicon_entries": len(lex),
        "pct_same_spelling": round(lex["same"].mean() * 100, 1),
        "usable_words": len(usable),
    }
    return stats, usable

"""Words in both sentences / words in either sentence."""
def jaccard(sentence_a, sentence_b):
    words_a, words_b = set(clean_words(sentence_a)), set(clean_words(sentence_b))
    if not words_a or not words_b:
        return None
    return len(words_a & words_b) / len(words_a | words_b)

"""Average Jaccard overlap for every pair of languages."""
def pairwise_similarity(sentences, names):
    matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            if a == b:
                matrix.loc[a, b] = 1.0          # a language fully overlaps itself
                continue
            pairs = sentences[[a, b]].dropna()
            scores = [jaccard(x, y) for x, y in zip(pairs[a], pairs[b])]
            scores = [s for s in scores if s is not None]
            matrix.loc[a, b] = sum(scores) / len(scores)
    return matrix

# ---------------------------------------------------------------------------
# RQ2: shared, near-cognate and local-only words
# ---------------------------------------------------------------------------
# These use the cleaned corpus from neighbor.data, which drops the flagged
# cells (such as the misaligned Ngaju rows), and the labeler in neighbor.words,
# which the masking experiment will reuse.


"""One row per word of every local sentence, with its RQ2 label."""
def label_corpus(sentences, lang_names):
    rows = []
    for sentence in sentences:
        indonesian = sentence.text.get(IND)
        if indonesian is None:
            continue
        for name in lang_names:
            local = sentence.text.get(name)
            if local is None:
                continue
            words = label_sentence(local, indonesian, sentence.text.get(ENG))
            for w in words:
                rows.append({
                    "lang": name, "id": sentence.id, "index": w.index,
                    "n_words": len(words), "word": w.text, "label": w.label,
                    "match": w.match, "similarity": round(w.similarity, 3),
                    "length": len(w.text),
                    "position": w.index / max(len(words) - 1, 1),
                })
    return pd.DataFrame(rows)


"""Percent of each language's words that fall under each label."""
def label_shares(words):
    counts = words.groupby(["lang", "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(LABELS), fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    shares["words"] = counts.sum(axis=1)
    return shares.round(1)


"""For each language and group: how many sentences can be masked, and how much."""
def group_coverage(words):
    sentences = words.groupby("lang")["id"].nunique()
    rows = []
    for (lang, group), part in words[words["label"].isin(GROUPS)].groupby(["lang", "label"]):
        per_sentence = part.groupby("id").size()
        rows.append({
            "lang": lang, "group": group,
            "pct_sentences": round(100 * len(per_sentence) / sentences[lang], 1),
            "mean_per_sentence": round(per_sentence.sum() / sentences[lang], 2),
            "mean_length": round(part["length"].mean(), 2),
            "mean_position": round(part["position"].mean(), 2),
        })
    return pd.DataFrame(rows)


"""Percent of each group's words with a length-matched control in the same sentence.

A random control mask for a group is drawn from the sentence's other content
words. A word can be matched on length if some word outside its group, in the
same sentence, is within ``tolerance`` characters of it.
"""
def length_matchable(words, tolerance=1):
    content = words[words["label"].isin(GROUPS)]
    rows = []
    for (lang, group), part in content.groupby(["lang", "label"]):
        others = content[(content["lang"] == lang) & (content["label"] != group)]
        other_lengths = others.groupby("id")["length"].apply(list).to_dict()
        matched = [
            any(abs(length - o) <= tolerance for o in other_lengths.get(sid, []))
            for sid, length in zip(part["id"], part["length"])
        ]
        rows.append({"lang": lang, "group": group,
                     "pct_length_matchable": round(100 * sum(matched) / len(matched), 1)})
    return pd.DataFrame(rows)


"""How often a near-cognate's Indonesian match agrees with the lexicon.

Only near-cognates whose local form is in the lexicon can be checked. A match
agrees if it is one of the form's Indonesian headwords, or starts or ends with
one, so that affixed forms like "rasanya" for "rasa" count. Many correct
cognates still fail this check because the lexicon lists a synonym, so the
rate is a lower bound on precision.
"""
def cognate_agreement(words):
    rows = []
    for lang, part in words[words["label"] == NEAR_COGNATE].groupby("lang"):
        lexicon = {}
        for entry in load_clean_lexicon(LANGS.get(lang, lang)):
            lexicon.setdefault(entry.local.lower(), set()).add(entry.indonesian.lower())
        checked = agreed = 0
        for word, match in zip(part["word"].str.lower().str.strip("'"), part["match"]):
            if word not in lexicon:
                continue
            checked += 1
            agreed += any(
                match == h or (len(h) >= 3 and (match.startswith(h) or match.endswith(h)))
                for h in lexicon[word]
            )
        rows.append({"lang": lang, "near_cognates": len(part), "in_lexicon": checked,
                     "pct_agree": round(100 * agreed / checked, 1) if checked else None})
    return pd.DataFrame(rows)


"""A random sample of content words to label by hand, with an empty column for the label."""
def handcheck_sample(words, langs, n_per_lang=25, seed=0):
    content = words[words["label"].isin(GROUPS) & words["lang"].isin(langs)]
    sample = (content.groupby("lang", group_keys=False)
              .apply(lambda g: g.sample(min(n_per_lang, len(g)), random_state=seed)))
    sample = sample[["lang", "id", "word", "match", "similarity", "label"]]
    return sample.assign(human_label="")
