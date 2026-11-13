import pandas as pd
import matplotlib.pyplot as plt
from eda.constants import LANGS, IND, ENG, FIGURES_DIR, TABLES_DIR
from eda.data_utils import load_split
from eda.analysis import (
    closeness, lexicon_stats, pairwise_similarity,
    label_corpus, label_shares, group_coverage, length_matchable,
    cognate_agreement, handcheck_sample,
)
from neighbor.data import load_sentences
from neighbor.words import GROUPS, NAME, NUMBER

# Colors for the RQ2 word groups, from the dataviz skill's categorical palette,
# checked with its validator. Excluded words (names, numbers) are gray.
GROUP_COLORS = {"shared": "#2a78d6", "near_cognate": "#eb6834",
                "local_only": "#1baf7a", "excluded": "#b5b3ad"}
GROUP_NAMES = {"shared": "Shared", "near_cognate": "Near-cognate",
               "local_only": "Local-only", "excluded": "Name or number"}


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

# ---------------------------------------------------------------------------
# RQ2: shared, near-cognate and local-only words
# ---------------------------------------------------------------------------

def step9_rq2_labels():
    """Label every word of the cleaned test split. Flagged cells are left out."""
    words = label_corpus(load_sentences("test"), list(LANGS.values()))
    words["lang"] = words["lang"].map({name: code for code, name in LANGS.items()})
    words.to_csv(TABLES_DIR / "rq2_word_labels.csv", index=False)
    print(f"Labeled {len(words)} words in {words.groupby('lang')['id'].nunique().sum()} sentences")
    return words

def step10_rq2_tables(words, summary):
    order = summary["lang"].tolist()   # closest to Indonesian first

    shares = label_shares(words).reindex(order)
    shares.index.name = "lang"
    shares.to_csv(TABLES_DIR / "rq2_label_shares.csv")
    print("\n% of words per label")
    print(shares.to_string())

    groups = group_coverage(words).merge(length_matchable(words), on=["lang", "group"])
    groups["lang"] = pd.Categorical(groups["lang"], order, ordered=True)
    groups["group"] = pd.Categorical(groups["group"], GROUPS, ordered=True)
    groups = groups.sort_values(["lang", "group"])
    groups.to_csv(TABLES_DIR / "rq2_groups.csv", index=False)
    print("\nPer group: coverage, word length, position, length-matchable controls")
    print(groups.to_string(index=False))

    agreement = cognate_agreement(words).set_index("lang").reindex(order).reset_index()
    agreement.to_csv(TABLES_DIR / "rq2_cognate_check.csv", index=False)
    print("\nNear-cognates whose Indonesian match agrees with the lexicon")
    print(agreement.to_string(index=False))

    sample = handcheck_sample(words, ["jav", "sun"])
    sample.to_csv(TABLES_DIR / "rq2_handcheck_sample.csv", index=False)
    print(f"\nWrote {len(sample)} words to label by hand to rq2_handcheck_sample.csv")
    return shares, groups

def step11_rq2_charts(shares, groups):
    # Stacked bar: what each language's words are made of.
    parts = shares[list(GROUPS)].copy()
    parts["excluded"] = shares[NAME] + shares[NUMBER]
    langs = parts.index[::-1]            # closest to Indonesian at the top
    fig, ax = plt.subplots(figsize=(7, 4.5))
    left = pd.Series(0.0, index=langs)
    for key in ["shared", "near_cognate", "local_only", "excluded"]:
        values = parts.loc[langs, key]
        ax.barh(langs, values, left=left, color=GROUP_COLORS[key],
                edgecolor="white", linewidth=2, label=GROUP_NAMES[key])
        if key != "excluded":
            for y, (v, l) in enumerate(zip(values, left)):
                if v >= 6:
                    ax.text(l + v / 2, y, f"{v:.0f}", ha="center", va="center",
                            fontsize=8, color="white" if key == "shared" else "black")
        left += values
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of words in the test split")
    ax.set_title("RQ2 word groups, closest language to Indonesian at the top")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rq2_word_groups.png", dpi=150)
    plt.close(fig)

    # Grouped bar: mean word length per group, which random controls must match.
    lengths = groups.pivot(index="lang", columns="group", values="mean_length")[list(GROUPS)]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.27
    x = range(len(lengths))
    for k, key in enumerate(GROUPS):
        ax.bar([i + (k - 1) * width for i in x], lengths[key], width,
               color=GROUP_COLORS[key], edgecolor="white", linewidth=1.5, label=GROUP_NAMES[key])
    ax.set_xticks(list(x), lengths.index)
    ax.set_ylabel("Mean word length (characters)")
    ax.set_title("Word length by group, closest language to Indonesian on the left")
    ax.legend(ncol=3, frameon=False, fontsize=8)
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rq2_word_length.png", dpi=150)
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
    words = step9_rq2_labels()
    shares, groups = step10_rq2_tables(words, summary)
    step11_rq2_charts(shares, groups)

if __name__ == "__main__":
    main()