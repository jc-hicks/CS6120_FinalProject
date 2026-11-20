import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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

# Figures in the paper's appendix are drawn at their printed size, one ACL column
# (7.7 cm) wide with 8 pt text, so LaTeX does not shrink them, and saved as PDF
# with embedded TrueType fonts (ACL requires embedded fonts).
COLUMN_WIDTH = 7.7 / 2.54   # inches
PRINT_STYLE = {
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42,
}
# Sequential blue for magnitudes, light to dark: the dataviz skill's ramp, steps 100-700.
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
INK = "#0b0b0b"   # near-black text


def ink_on(rgb):
    """White or near-black, whichever contrasts more with a fill color."""
    def channel(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * channel(rgb[0]) + 0.7152 * channel(rgb[1]) + 0.0722 * channel(rgb[2])
    return "white" if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.05 else INK


def save_print_figure(fig, name):
    """Save a paper figure as PDF (for LaTeX) and PNG (for quick viewing)."""
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300)
    plt.close(fig)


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
    values = matrix.values.astype(float)
    np.fill_diagonal(values, np.nan)   # a language with itself is always 1: left blank

    n, vmax = len(order), 0.3
    cmap = BLUE_RAMP.with_extremes(bad="white")
    with plt.rc_context(PRINT_STYLE):
        # Fixed margins in inches, so labels never clip whatever the output format.
        left, bottom, side, top = 0.34, 0.32, 1.95, 0.06
        fig = plt.figure(figsize=(COLUMN_WIDTH, bottom + side + top))
        w, h = fig.get_size_inches()
        ax = fig.add_axes([left / w, bottom / h, side / w, side / h])
        cax = fig.add_axes([(left + side + 0.1) / w, bottom / h, 0.1 / w, side / h])
        im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=vmax)
        ax.set_xticks(range(n), order, rotation=90)
        ax.set_yticks(range(n), order)
        # White gaps between cells instead of borders.
        ax.set_xticks([i + 0.5 for i in range(n - 1)], minor=True)
        ax.set_yticks([i + 0.5 for i in range(n - 1)], minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i in range(n):
            for j in range(n):
                if i != j:
                    v = values[i, j]
                    ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center",
                            fontsize=7, color=ink_on(cmap(v / vmax)))
        bar = fig.colorbar(im, cax=cax)
        bar.set_label("Jaccard overlap")
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0)
        save_print_figure(fig, "pairwise_similarity")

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

def step11_rq2_charts(shares):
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

def step12_rq2_length_chart(groups):
    """Grouped bar: mean word length per group, which random controls must match."""
    lengths = groups.pivot(index="lang", columns="group", values="mean_length")[list(GROUPS)]
    lengths = lengths.reindex(groups["lang"].unique())   # closest to Indonesian first
    with plt.rc_context(PRINT_STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.0))
        width = 0.27
        x = range(len(lengths))
        for k, key in enumerate(GROUPS):
            ax.bar([i + (k - 1) * width for i in x], lengths[key], width,
                   color=GROUP_COLORS[key], edgecolor="white", linewidth=0.5,
                   label=GROUP_NAMES[key])
        ax.set_xticks(list(x), lengths.index, rotation=90)
        ax.set_ylabel("Mean length (characters)")
        ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                  handlelength=1, columnspacing=1.2, borderaxespad=0.2)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        save_print_figure(fig, "rq2_word_length")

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
    step11_rq2_charts(shares)
    step12_rq2_length_chart(groups)

if __name__ == "__main__":
    main()