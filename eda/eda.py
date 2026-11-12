import pandas as pd
import matplotlib.pyplot as plt
from eda.constants import LANGS, IND, ENG, FIGURES_DIR, TABLES_DIR
from eda.data_utils import load_split
from eda.analysis import closeness, lexicon_stats, pairwise_similarity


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

def step7_heatmap(test):
    names = list(LANGS.values()) + [IND]
    codes = list(LANGS.keys()) + ["ind"]
    matrix = pairwise_similarity(test, names)
    matrix.index, matrix.columns = codes, codes
    matrix.to_csv(TABLES_DIR / "pairwise_similarity.csv")

    order = matrix["ind"].sort_values(ascending=False).index   # closest to Indonesian first
    matrix = matrix.loc[order, order]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix.values, cmap="Blues")
    ax.set_xticks(range(len(order)), order, rotation=45)
    ax.set_yticks(range(len(order)), order)
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{matrix.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Word overlap (Jaccard)")
    ax.set_title("Pairwise word overlap between languages")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pairwise_similarity.png")
    plt.close(fig)

def step8_scatter(summary):
    fig, ax = plt.subplots()
    ax.scatter(summary["word_share"], summary["pct_same_spelling"])
    for _, row in summary.iterrows():
        ax.annotate(row["lang"], (row["word_share"], row["pct_same_spelling"]))
    ax.set_xlabel("Word share with Indonesian (sentences)")
    ax.set_ylabel("% lexicon words spelled like Indonesian")
    ax.set_title("Two views of closeness to Indonesian")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "closeness_vs_spelling.png")
    plt.close(fig)

def main():
    test = step1_load()
    step2_example(test)
    closeness_table = step3_closeness(test)
    lexicon_table, usable_words = step4_usable_words()
    summary = step5_save(closeness_table, lexicon_table, usable_words)
    step6_charts(summary)
    step7_heatmap(test)
    step8_scatter(summary)

if __name__ == "__main__":
    main()