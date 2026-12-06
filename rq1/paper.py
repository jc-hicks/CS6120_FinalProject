"""The RQ1 figure and table for the final paper, from the saved results.

    python -m rq1.paper

Writes, for every model folder in results/rq1/ that has the full run:

- results/rq1/figures/rq1_paper_layers.pdf/.png: one row per model, three
  panels per row, layer on the x axis:
  (a) logit lens: P(Indonesian) and P(English) for the main experiment
      (local -> English) and the positive control (local -> Indonesian), on
      correctly translated words, pooled over languages; layers before the
      first decodable one are shaded;
  (b) retrieval: how often the word's hidden state is nearest to its own
      Indonesian or English translation among the language's 150 candidates;
  (c) causal patching: how often the English answer stays correct when the
      word's hidden state is replaced by that of its Indonesian or English
      translation, or of an unrelated word.
- results/rq1/figures/rq1_paper_table.tex: per-language accuracy and the
  spelling-controlled similarity gap for each model, with Spearman's rho
  against closeness and its Holm-adjusted p.
- results/rq1/figures/rq1_paper_numbers.csv: the numbers the paper's text
  quotes (decodable layer, retrieval peak, patching rates and word-level sign
  tests, middle-layer similarity gaps), one row per model.

Patching is summarized over the layers before the word's information has
moved on: up to the last layer at which an unrelated word's state still
breaks the answer for most words (both unrelated conditions below 50%).
The sign test compares, word by word, the share of those layers at which the
answer stays correct (and the mean log probability ratio) with the Indonesian
versus the English state swapped in; ties are dropped (exact two-sided test,
neighbor.stats.mcnemar_exact).

Every number comes from the result files. Needs matplotlib and pandas.
"""

import os

import numpy as np
import pandas as pd

from rq1 import FILES, LANG_NAMES
from rq1.analysis import ALL, DECODABLE_RANK, first_stable_layer
from rq1.figure import ENGLISH, GRID, INDONESIAN, INK, MUTED, PRINT_STYLE, transfer_layer
from neighbor.stats import mcnemar_exact

RESULTS = "results/rq1"
OUT_DIR = os.path.join(RESULTS, "figures")
MODELS = (("gemma-4-E4B", "Gemma 4 E4B"), ("qwen2.5-7b", "Qwen2.5-7B"))
CANDIDATES = 150   # retrieval candidates per language (the sampled words)
UNRELATED = "#8c8c8c"


def model_dirs(results=RESULTS):
    """The models whose folders have every file the paper uses."""
    needed = [FILES["curves"], FILES["ranks"], FILES["peaks"], FILES["correlations"],
              "early_retrieval_summary.csv", "early_patching.csv"]
    found = []
    for slug, name in MODELS:
        d = os.path.join(results, slug)
        if all(os.path.exists(os.path.join(d, f)) for f in needed):
            found.append((d, name))
        else:
            print(f"Skipping {d}: missing result files")
    return found


def pooled_curve(d, experiment):
    curves = pd.read_csv(os.path.join(d, FILES["curves"]), keep_default_na=False)
    c = curves[(curves["experiment"] == experiment) & (curves["subset"] == "correct") & (curves["lang"] == ALL)]
    c = c.assign(layer=c["layer"].astype(int)).set_index("layer").sort_index()
    return c[["p_ind", "p_eng"]].astype(float)


def decodable(d):
    ranks = pd.read_csv(os.path.join(d, FILES["ranks"]), keep_default_na=False)
    r = ranks[(ranks["experiment"] == "main") & (ranks["subset"] == "correct") & (ranks["lang"] == ALL)]
    r = r.assign(layer=r["layer"].astype(int)).set_index("layer").sort_index()
    return first_stable_layer(r["median_rank_eng"].astype(float) < DECODABLE_RANK)


def patching_curve(d):
    p = pd.read_csv(os.path.join(d, "early_patching.csv"))
    return p.groupby(["layer", "condition"])["still_correct"].mean().unstack()


def draw_row(axes, d, name, first_row, last_row):
    main, control = pooled_curve(d, "main"), pooled_curve(d, "control")
    start = decodable(d)
    n_layers = int(main.index.max())

    ax = axes[0]
    floor = 1e-6
    for curve, style, label in ((main, "-", "local→English"), (control, "--", "local→Indonesian (control)")):
        ax.plot(curve.index, curve["p_eng"].clip(lower=floor), style, color=ENGLISH, lw=1.1,
                label=f"P(English), {label}")
        ax.plot(curve.index, curve["p_ind"].clip(lower=floor), style, color=INDONESIAN, lw=1.1,
                label=f"P(Indonesian), {label}")
    ax.set_yscale("log")
    ax.set_ylim(floor, 1)
    ax.axvspan(0, start - 0.5, color="#f0f0f0", zorder=0)
    ax.text((start - 0.5) / 2, 0.25, f"not decodable\n(layers 0–{start - 1})", ha="center", va="center",
            fontsize=6, color=MUTED)
    ax.set_ylabel(f"{name}\nprobability (log)")

    ax = axes[1]
    ret = pd.read_csv(os.path.join(d, "early_retrieval_summary.csv")).set_index("layer").sort_index()
    ax.plot(ret.index, 100 * ret["top1_ind"], color=INDONESIAN, lw=1.1, label="Indonesian translation")
    ax.plot(ret.index, 100 * ret["top1_eng"], color=ENGLISH, lw=1.1, label="English translation")
    ax.axhline(100 / CANDIDATES, color=UNRELATED, lw=0.8, ls=":")
    ax.set_ylim(0, 30)
    ax.set_ylabel("nearest of 150 (%)")

    ax = axes[2]
    patch = patching_curve(d)
    ax.plot(patch.index, 100 * patch["indonesian"], color=INDONESIAN, lw=1.1)
    ax.plot(patch.index, 100 * patch["english"], color=ENGLISH, lw=1.1)
    unrelated = patch[[c for c in ("unrelated_indonesian", "unrelated_english") if c in patch]].mean(axis=1)
    ax.plot(patch.index, 100 * unrelated, color=UNRELATED, lw=1.1)
    ax.set_ylim(0, 102)
    ax.set_ylabel("answer still correct (%)")

    for ax in axes:
        ax.set_xlim(0, n_layers)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.spines[["top", "right"]].set_visible(False)
        if last_row:
            ax.set_xlabel("layer")
    if first_row:
        titles = ("(a) logit lens", "(b) retrieval", "(c) causal patching")
        for ax, t in zip(axes, titles):
            ax.set_title(t, fontsize=7.5, loc="left", color=INK)


def figure(results=RESULTS, out=os.path.join(OUT_DIR, "rq1_paper_layers")):
    import matplotlib.pyplot as plt

    found = model_dirs(results)
    if not found:
        return None
    with plt.rc_context(PRINT_STYLE):
        from matplotlib.lines import Line2D

        fig, axes = plt.subplots(len(found), 3, figsize=(6.3, 1.38 * len(found) + 0.3), squeeze=False)
        for i, (d, name) in enumerate(found):
            draw_row(axes[i], d, name, i == 0, i == len(found) - 1)
        handles = [Line2D([], [], color=INDONESIAN, lw=1.1, label="Indonesian"),
                   Line2D([], [], color=ENGLISH, lw=1.1, label="English"),
                   Line2D([], [], color=UNRELATED, lw=1.1, label="unrelated word (c)"),
                   Line2D([], [], color=UNRELATED, lw=0.8, ls=":", label="chance (b)"),
                   Line2D([], [], color=INK, lw=1.1, label="(a) prompt: local→English"),
                   Line2D([], [], color=INK, lw=1.1, ls="--", label="(a) control: local→Indonesian")]
        fig.tight_layout(h_pad=0.6, w_pad=0.9, rect=(0, 0, 1, 0.93))
        fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6,
                   handlelength=2.2, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out + ".pdf", metadata={"CreationDate": None}, bbox_inches="tight")
        fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"Wrote {out}.pdf and {out}.png")
    return out


def fmt_p(p):
    if p != p:
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.2f}" if p >= 0.01 else f"{p:.3f}"


def table(results=RESULTS, out=os.path.join(OUT_DIR, "rq1_paper_table.tex")):
    found = model_dirs(results)
    if not found:
        return None
    peaks = {name: pd.read_csv(os.path.join(d, FILES["peaks"])).set_index("language") for d, name in found}
    cors = {name: pd.read_csv(os.path.join(d, FILES["correlations"])).set_index("y") for d, name in found}
    names = [name for _, name in found]
    first = peaks[names[0]]
    cols = "l r " + " ".join("r r" for _ in names)
    lines = [r"\begin{tabular}{" + cols.replace(" ", "") + "}", r"\toprule",
             " & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + r" \\",
             "".join(rf"\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(names))),
             "Lang & Close. & " + " & ".join("Acc. & Gap" for _ in names) + r" \\", r"\midrule"]
    for lang in LANG_NAMES:
        cells = [lang, f"{first.loc[lang, 'closeness']:.2f}"]
        for n in names:
            row = peaks[n].loc[lang]
            gap = 100 * row["sim_gap_mid_spelling"]
            star = "$^*$" if row["sim_gap_mid_spelling_low"] > 0 else ""
            cells += [f"{100 * row['accuracy']:.0f}", f"{gap:+.1f}".replace("-", "$-$") + star]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for label, key in ((r"$\rho$ with closeness", "rho"), (r"Holm $p$", "p_holm")):
        cells = [label, ""]
        for n in names:
            for y in ("accuracy", "sim_gap_mid_spelling"):
                v = cors[n].loc[y, key]
                cells.append(f"{v:+.2f}".replace("-", "$-$") if key == "rho" else fmt_p(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {out}")
    return out


def numbers(results=RESULTS, out=os.path.join(OUT_DIR, "rq1_paper_numbers.csv")):
    rows = []
    for d, name in model_dirs(results):
        row = {"model": name, "decodable_from": decodable(d)}
        peaks = pd.read_csv(os.path.join(d, FILES["peaks"]))
        row["accuracy_mean"] = peaks["accuracy"].mean()
        row["control_accuracy_mean"] = peaks["control_accuracy"].mean()
        ret = pd.read_csv(os.path.join(d, "early_retrieval_summary.csv")).set_index("layer").sort_index()
        top = int(ret["top1_ind"].idxmax())
        row.update({"retrieval_peak_layer": top, "retrieval_peak_ind": ret.loc[top, "top1_ind"],
                    "retrieval_peak_eng": ret.loc[top, "top1_eng"], "retrieval_layer0_ind": ret.loc[0, "top1_ind"],
                    "retrieval_layer0_eng": ret.loc[0, "top1_eng"],
                    "retrieval_ind_ahead_layers": int((ret["top1_ind"] > ret["top1_eng"]).sum()),
                    "retrieval_layers": len(ret)})
        patch = pd.read_csv(os.path.join(d, "early_patching.csv"))
        last = transfer_layer(patching_curve(d))
        early = patch[patch["layer"] <= last]
        row.update({"patch_last_layer": last, "patch_words": early.drop_duplicates(["lang", "local"]).shape[0]})
        for cond, v in early.groupby("condition")["still_correct"].mean().items():
            row[f"patch_still_{cond}"] = v
        for cond, v in early.groupby("condition")["retained"].median().items():
            row[f"patch_retained_median_{cond}"] = v
        words = early.assign(log_ratio=np.log(early["retained"].clip(lower=1e-12)))
        for measure, col in (("still", "still_correct"), ("retained", "log_ratio")):
            w = words.pivot_table(index=["lang", "local"], columns="condition", values=col, aggfunc="mean")
            ind, eng = int((w["indonesian"] > w["english"]).sum()), int((w["indonesian"] < w["english"]).sum())
            row.update({f"sign_{measure}_ind": ind, f"sign_{measure}_eng": eng,
                        f"sign_{measure}_p": mcnemar_exact(ind, eng)})
        gaps = pd.read_csv(os.path.join(d, FILES["similarity_gap"]), keep_default_na=False)
        for subset in ("all", "spelling"):
            g = gaps[(gaps["subset"] == subset) & (gaps["lang"] == ALL) & (gaps["layer"] == "mid")].iloc[0]
            row.update({f"sim_mid_{subset}": float(g["diff"]), f"sim_mid_{subset}_low": float(g["diff_low"]),
                        f"sim_mid_{subset}_high": float(g["diff_high"]), f"sim_mid_{subset}_words": int(g["words"])})
        rows.append(row)
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Wrote {out}")
    return table


def main():
    figure()
    table()
    print(numbers().T.to_string())


if __name__ == "__main__":
    main()
