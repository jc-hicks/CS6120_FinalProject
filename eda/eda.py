import pandas as pd
import matplotlib.pyplot as plt
from eda.constants import LANGS, IND, ENG, FIGURES_DIR, TABLES_DIR
from eda.data_utils import load_split
from eda.analysis import closeness, lexicon_stats


def step1_load():
    train, valid, test = load_split("train"), load_split("valid"), load_split("test")
    print("Columns:", test.columns.tolist())
    print(f"Sentences -> train: {len(train)}, valid: {len(valid)}, test: {len(test)}")
    return test

# display samples
def step2_example(test):
    row = test.iloc[0]
    for code, name in LANGS.items():
        print(f"{code}: {row[name]}")
    print(f"ind: {row[IND]}")
    print(f"eng: {row[ENG]}")

def step3_closeness(test):
    rows = []
    for code, name in LANGS.items():
        score, n = closeness(test, name)
        rows.append({"lang": code, "test_pairs": n, "word_share": round(score, 2)})
    table = pd.DataFrame(rows).sort_values("word_share", ascending=False)
    print(table.to_string(index=False))
    return table

def step4_usable_words():
    rows, usable_lists = [], []
    for code, name in LANGS.items():
        stats, usable = lexicon_stats(name)
        rows.append({"lang": code, **stats})
        usable_lists.append(usable.assign(lang=code))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    return table, pd.concat(usable_lists)

def step5_save(closeness_table, lexicon_table, usable_words):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary = closeness_table.merge(lexicon_table, on="lang")
    summary.to_csv(TABLES_DIR / "summary.csv", index=False)
    usable_words.to_csv(TABLES_DIR / "usable_words.csv", index=False)
    print(summary.to_string(index=False))
    return summary

def step6_charts(summary):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary.plot.bar(x="lang", y="word_share", legend=False)
    plt.ylabel("Word share with Indonesian")
    plt.title("Closeness to Indonesian")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "closeness.png")
    plt.close()

    summary.plot.bar(x="lang", y="usable_words", legend=False)
    plt.ylabel("Usable words")
    plt.title("Usable lexicon words per language")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "usable_words.png")
    plt.close()


def main():
    test = step1_load()
    step2_example(test)
    closeness_table = step3_closeness(test)
    lexicon_table, usable_words = step4_usable_words()
    summary = step5_save(closeness_table, lexicon_table, usable_words)
    step6_charts(summary)

if __name__ == "__main__":
    main()