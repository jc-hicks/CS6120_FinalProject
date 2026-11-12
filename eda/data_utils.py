import pandas as pd
from eda.constants import MT_DIR, LEXICON_DIR, IND

def load_split(split):
    return pd.read_csv(MT_DIR / f"{split}.csv")

def load_lexicon(lang_name):
    lex = pd.read_csv(LEXICON_DIR / f"{lang_name}.csv")
    lex = lex[[IND, lang_name]].dropna()
    lex.columns = ["indonesian", "local"]
    return lex

