import pandas as pd
from eda.constants import IND
from eda.data_utils import load_lexicon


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