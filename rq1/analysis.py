"""RQ1 tables and statistics from the saved CSVs. Needs pandas and NumPy, no GPU.

    from rq1 import analysis
    analysis.run_all("results/rq1/gemma-4-E4B", "eda/tables/summary.csv")

Writes, in the model's folder:

- layer_curves.csv: mean Indonesian and English probability per layer, for
  each experiment, language ("all" pools them) and subset (all words, or the
  ones translated correctly at the last layer).
- rank_view.csv: median rank of each target per layer, the same breakdown.
- similarity_gap.csv: per layer, how much closer a local word is to its
  Indonesian than to its English translation, each measured above an
  unrelated-word baseline, with 95% bootstrap intervals over words. Subset
  "spelling" keeps the words whose local and Indonesian forms differ strongly.
- peaks.csv: one row per language (neighbor.stats correlation reads it).
- correlations.csv: Spearman's rho of each measure against closeness, with
  exact permutation p-values, Holm-adjusted, and bootstrap intervals for the
  peak layer and the similarity gap.

The bootstrap and correlation functions are James's, from neighbor.stats.
"""

import json
import os

import numpy as np
import pandas as pd

from neighbor.stats import SEED as STATS_SEED, bootstrap, holm, rank_correlation, spearman
from rq1 import FILES, LANG_NAMES, SPELLING_DISTANCE

ALL = "all"
DECODABLE_RANK = 1000   # a layer is decodable once the English answer's median rank stays below this
DECODABLE_PROB = 1e-3   # fallback without ranks: mean English probability stays above this


def middle_layers(n_layers):
    """The middle third of the layers, fixed before looking at the results: 14-27 for 42 layers."""
    return list(range(n_layers // 3, 2 * n_layers // 3))


def read(path):
    """A results CSV, or None if it is not there. Words are kept as strings."""
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, keep_default_na=False)
    if "correct" in df:
        df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1"])
    return df


def load_results(out_dir):
    """{name: DataFrame or None} for one model's folder.

    Without main_layer_probs.csv, the first Gemma run (rq1_layer_probs.csv,
    same prompts, no ranks) stands in as the main experiment.
    """
    results = {name: read(os.path.join(out_dir, FILES[name]))
               for name in ("main", "control", "similarity", "learned", "learned_fit")}
    if results["main"] is None:
        legacy = read(os.path.join(out_dir, FILES["legacy_main"]))
        if legacy is not None:
            print(f"Using the first run ({FILES['legacy_main']}) as the main experiment; it has no ranks.")
            results["main"] = legacy.assign(target="english", lens="logit")
    info_path = os.path.join(out_dir, FILES["info"])
    results["info"] = json.load(open(info_path)) if os.path.exists(info_path) else {}
    return results


def closeness_table(summary_csv):
    """Language code -> word share with Indonesian (the closeness measure)."""
    return pd.read_csv(summary_csv, keep_default_na=False).set_index("lang")["word_share"].astype(float).to_dict()


def n_layers_of(df):
    return int(df["layer"].max())


def with_pooled(df):
    """The rows once per language and once more under language "all"."""
    return pd.concat([df, df.assign(lang=ALL)])


def subsets(df):
    """(name, rows) for all words and for correctly translated ones."""
    return [(ALL, df), ("correct", df[df["correct"]])]


# --- curves, ranks, peaks -------------------------------------------------------------

def layer_curves(experiments):
    """Mean probabilities per layer. experiments: {name: DataFrame of tracking rows}."""
    parts = []
    for name, df in experiments.items():
        if df is None:
            continue
        for subset, rows in subsets(with_pooled(df)):
            curve = rows.groupby(["lang", "layer"]).agg(p_ind=("p_ind", "mean"), p_eng=("p_eng", "mean"),
                                                        words=("local", "nunique")).reset_index()
            parts.append(curve.assign(experiment=name, subset=subset))
    return pd.concat(parts)[["experiment", "subset", "lang", "layer", "words", "p_ind", "p_eng"]]


def rank_view(experiments):
    """Median rank of the Indonesian and English targets per layer (1 = top guess)."""
    parts = []
    for name, df in experiments.items():
        if df is None or "rank_ind" not in df:
            continue
        for subset, rows in subsets(with_pooled(df)):
            ranks = rows.groupby(["lang", "layer"]).agg(median_rank_ind=("rank_ind", "median"),
                                                        median_rank_eng=("rank_eng", "median"),
                                                        ind_first=("rank_ind", lambda r: float((r == 1).mean())),
                                                        eng_first=("rank_eng", lambda r: float((r == 1).mean())),
                                                        words=("local", "nunique")).reset_index()
            parts.append(ranks.assign(experiment=name, subset=subset))
    return pd.concat(parts) if parts else None


def peak(df, column):
    """(layer, value) where the mean of column over words is highest, or (nan, nan) for no words."""
    if df.empty:
        return np.nan, np.nan
    curve = df.groupby("layer")[column].mean()
    return int(curve.idxmax()), float(curve.max())


def first_stable_layer(ok):
    """The first layer from which a per-layer boolean Series stays True (the last layer if none)."""
    layers = ok.index.tolist()
    for i, layer in enumerate(layers):
        if ok.iloc[i:].all():
            return int(layer)
    return int(layers[-1])


def decodable_from(main):
    """The first layer from which the logit lens reads the English answer, from the data.

    On correctly translated words: the first layer from which the median rank
    of the English answer stays below DECODABLE_RANK. Without ranks (the first
    run), the first layer from which its mean probability stays above
    DECODABLE_PROB.
    """
    rows = main[main["correct"]]
    if "rank_eng" in rows:
        return first_stable_layer(rows.groupby("layer")["rank_eng"].median() < DECODABLE_RANK)
    return first_stable_layer(rows.groupby("layer")["p_eng"].mean() > DECODABLE_PROB)


def word_matrix(df, column):
    """(words table, array words x layers) of one column, one row per (lang, local)."""
    wide = df.pivot_table(index=["lang", "local"], columns="layer", values=column, aggfunc="first")
    return wide.index.to_frame(index=False), wide.to_numpy()


# --- similarity -------------------------------------------------------------------------

def similarity_differences(sim):
    """Per word and layer: (local~Indonesian above baseline) - (local~best English above baseline)."""
    sim = sim.assign(gap_ind=sim["sim_ind"] - sim["base_ind"],
                     gap_eng=sim["sim_eng_best"] - sim["base_eng_best"],
                     gap_eng_first=sim["sim_eng_first"] - sim["base_eng_first"])
    return sim.assign(diff=sim["gap_ind"] - sim["gap_eng"])


def spelling_subset(sim):
    """Rows of the words whose local and Indonesian forms differ strongly (edit distance >= 0.5)."""
    distance = sim.groupby(["lang", "local"])["edit_distance"].transform("min").astype(float)
    return sim[distance >= SPELLING_DISTANCE]


def similarity_gap(sim, resamples=10_000, seed=STATS_SEED):
    """Mean gaps per layer and over the middle layers, with 95% bootstrap intervals over words.

    Rows per subset ("all", "spelling": edit distance >= SPELLING_DISTANCE),
    language and layer, plus layer "mid" (the middle-layer mean). Language
    "all" resamples words within each language.
    """
    sim = similarity_differences(sim)
    mid = middle_layers(n_layers_of(sim))
    rows = []
    for subset, data in ((ALL, sim), ("spelling", spelling_subset(sim))):
        for lang in [*LANG_NAMES, ALL]:
            d = data if lang == ALL else data[data["lang"] == lang]
            if d.empty:
                continue
            words, diff = word_matrix(d, "diff")
            _, gap_ind = word_matrix(d, "gap_ind")
            _, gap_eng = word_matrix(d, "gap_eng")
            strata = words["lang"].tolist() if lang == ALL else None
            layers = list(range(diff.shape[1]))

            def statistic(idx):
                means = diff[idx].mean(axis=0)
                return {**{layer: means[layer] for layer in layers}, "mid": means[mid].mean()}

            est = bootstrap(statistic, len(diff), strata=strata, null=0.0, resamples=resamples, seed=seed)
            for layer in [*layers, "mid"]:
                cols = layers if layer != "mid" else mid
                pick = [layer] if layer != "mid" else cols
                rows.append({"subset": subset, "lang": lang, "layer": layer, "words": len(diff),
                             "gap_ind": float(gap_ind[:, pick].mean()), "gap_eng": float(gap_eng[:, pick].mean()),
                             "diff": est[layer].value, "diff_low": est[layer].low,
                             "diff_high": est[layer].high, "p": est[layer].p})
    return pd.DataFrame(rows)


# --- per-language summary and correlations -------------------------------------------

def language_summary(main, control, gaps, closeness):
    """One row per language: the input of `python -m neighbor.stats correlation`."""
    rows = []
    for lang, name in LANG_NAMES.items():
        d = main[main["lang"] == lang]
        first = d[d["layer"] == 0]
        layer_all, p_all = peak(d, "p_ind")
        layer_ok, p_ok = peak(d[d["correct"]], "p_ind")
        row = {"language": lang, "name": name, "closeness": closeness[lang], "words": len(first),
               "accuracy": round(float(first["correct"].mean()), 4), "correct_words": int(first["correct"].sum()),
               "peak_layer": layer_all, "peak_prob": p_all, "peak_layer_correct": layer_ok,
               "peak_prob_correct": p_ok}
        if control is not None and lang in set(control["lang"]):
            c = control[control["lang"] == lang]
            row["control_accuracy"] = round(float(c[c["layer"] == 0]["correct"].mean()), 4)
            row["control_eng_peak_layer"], row["control_eng_peak"] = peak(c[c["correct"]], "p_eng")
        if gaps is not None:
            for subset, suffix in ((ALL, ""), ("spelling", "_spelling")):
                g = gaps[(gaps["subset"] == subset) & (gaps["lang"] == lang) & (gaps["layer"] == "mid")]
                if len(g):
                    g = g.iloc[0]
                    row |= {f"sim_gap_mid{suffix}": g["diff"], f"sim_gap_mid{suffix}_low": g["diff_low"],
                            f"sim_gap_mid{suffix}_high": g["diff_high"], f"sim_words{suffix}": g["words"]}
        rows.append(row)
    return pd.DataFrame(rows)


CORRELATED = ("peak_layer", "peak_layer_correct", "peak_prob", "accuracy", "control_eng_peak_layer",
              "sim_gap_mid", "sim_gap_mid_spelling")


def correlations(peaks, main, sim, resamples=10_000, seed=STATS_SEED):
    """Spearman's rho of each measure against closeness, Holm-adjusted over the family.

    The peak layer and the middle-layer similarity gap also get a 95%
    bootstrap interval for rho: words are resampled within each language,
    every language's value is recomputed, then rho.
    """
    closeness = dict(zip(peaks["language"], peaks["closeness"]))
    rows = []
    for y in CORRELATED:
        if y not in peaks or peaks[y].isna().any():
            continue
        if peaks[y].nunique() < 2:
            # Every language has the same value: rho is undefined, and the row stays out of the Holm family.
            rows.append({"x": "closeness", "y": y, "n": len(peaks), "rho": float("nan"), "p": float("nan")})
            continue
        r = rank_correlation(peaks["closeness"].tolist(), peaks[y].tolist(), seed=seed)
        rows.append({"x": "closeness", "y": y, "n": len(peaks), "rho": r.value, "p": r.p})
    tested = [row for row in rows if row["p"] == row["p"]]
    for row, p in zip(tested, holm([r["p"] for r in tested])):
        row["p_holm"] = p

    def rho_interval(words, values, per_language):
        langs = words["lang"].to_numpy()
        x = [closeness[lang] for lang in LANG_NAMES]

        def statistic(idx):
            return spearman(x, [per_language(values[idx][langs[idx] == lang]) for lang in LANG_NAMES])

        return bootstrap(statistic, len(values), strata=langs.tolist(), resamples=resamples, seed=seed)

    intervals = {}
    words, p_ind = word_matrix(main, "p_ind")
    intervals["peak_layer"] = rho_interval(words, p_ind, lambda m: int(m.mean(axis=0).argmax()))
    if sim is not None:
        sim = similarity_differences(sim)
        mid = middle_layers(n_layers_of(sim))
        for y, data in (("sim_gap_mid", sim),
                        ("sim_gap_mid_spelling", spelling_subset(sim))):
            words, diff = word_matrix(data, "diff")
            if set(words["lang"]) == set(LANG_NAMES):
                intervals[y] = rho_interval(words, diff[:, mid].mean(axis=1), lambda v: v.mean())
    for row in rows:
        if row["y"] in intervals and row["rho"] == row["rho"]:
            row["rho_low"], row["rho_high"] = intervals[row["y"]].low, intervals[row["y"]].high
    return pd.DataFrame(rows)


def compare_with_first_run(legacy_csv, main_csv):
    """How closely a new main run reproduces the first Gemma run (same prompts)."""
    old, new = read(legacy_csv), read(main_csv)
    if old is None or new is None:
        return None
    merged = old.merge(new, on=["lang", "local", "layer"], suffixes=("_old", "_new"))
    words_old = old[["lang", "local"]].drop_duplicates()
    words_both = merged[["lang", "local"]].drop_duplicates()
    last = merged[merged["layer"] == merged["layer"].max()]
    return {"words_first_run": len(words_old), "words_in_both": len(words_both),
            "max_abs_diff_p_ind": float((merged["p_ind_old"] - merged["p_ind_new"]).abs().max()),
            "max_abs_diff_p_eng": float((merged["p_eng_old"] - merged["p_eng_new"]).abs().max()),
            "same_correct_share": float((last["correct_old"] == last["correct_new"]).mean())}


# --- everything -------------------------------------------------------------------------

def run_all(out_dir, summary_csv, resamples=10_000):
    """Every analysis output for one model's folder, from whatever results it has."""
    r = load_results(out_dir)
    if r["main"] is None:
        print(f"No main-experiment results in {out_dir}: run the experiment notebook first.")
        return r
    model = r["info"].get("slug") or os.path.basename(os.path.normpath(out_dir))
    experiments = {"main": r["main"], "control": r["control"], "learned": r["learned"]}
    missing = [name for name in ("control", "similarity") if r[name] is None]
    if missing:
        print("Not yet run for this model:", ", ".join(missing))

    def save(df, name):
        if df is not None:
            df.insert(0, "model", model)
            df.to_csv(os.path.join(out_dir, FILES[name]), index=False, na_rep="nan")
            print("Wrote", os.path.join(out_dir, FILES[name]))

    r["curves"] = layer_curves(experiments)
    r["ranks"] = rank_view(experiments)
    r["gaps"] = similarity_gap(r["similarity"], resamples) if r["similarity"] is not None else None
    r["peaks"] = language_summary(r["main"], r["control"], r["gaps"], closeness_table(summary_csv))
    r["correlations"] = correlations(r["peaks"], r["main"], r["similarity"], resamples)
    for df, name in ((r["curves"], "curves"), (r["ranks"], "ranks"), (r["gaps"], "similarity_gap"),
                     (r["peaks"], "peaks"), (r["correlations"], "correlations")):
        save(df, name)
    r["decodable_from"] = decodable_from(r["main"])
    return r
