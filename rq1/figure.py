"""The main RQ1 figure: what each layer of the model shows, from the saved results.

Run from the repo root after the analysis (rq1.analysis.run_all, or the
follow-up notebook's analysis cells):

    python -m rq1.figure                 # network diagram, two-column width (default)
    python -m rq1.figure --width column  # one ACL column
    python -m rq1.figure --style strips  # the earlier strip version

Network diagram (default), one panel per model: the layers, grouped into
BLOCKS blocks, as columns of three nodes (the local form, Indonesian,
English) between an input and an output node, with every node joined to every
node of the next column. A node's size and colour show how strongly that
block's hidden states read out as that form; a connection is darker where both
of its ends are strong, and the bold path follows the strongest form block by
block. The nodes are measured read-outs, not neurons.

- With the retrieval run (early_retrieval_summary.csv, Cell 10), there are
  two rows: a node is the share of words whose hidden state is nearest to
  their own Indonesian (or English) translation among the 150 sampled words,
  averaged over the block's layers and printed above it; node size and colour
  use one scale for all models. Under each block, the causal-patching run
  (early_patching.csv) gives the share of words whose English answer stays
  correct with the Indonesian (blue) or English (orange) state swapped in,
  over the block's layers up to the last one at which an unrelated word still
  breaks the answer (transfer_layer); later blocks read "word already read".
- Otherwise, with the Patchscope run (early_patchscope.csv), a node is the
  share of the block's read-outs decoded as that form, over all words and
  languages.
- Without it, the Indonesian and English nodes show the similarity of the
  word's hidden state to each translation above the unrelated-word baseline
  (similarity_gap.csv), scaled by the larger of the two, and there is no
  local-form row.

Orange rings mark the blocks the logit lens can decode, with ring width
growing with the main experiment's P(English) on correctly translated words;
blocks wholly before the first decodable layer are hatched. Block ranges,
layer counts and every value come from the result files.

Strip version (--style strips): the model's layers as a row of blocks, input
word on the left, output on the right, and beside each block four measured
signals, one strip each:

1. main experiment (local -> English): P(English), correctly translated words
2. main experiment: P(Indonesian), the same words
3. positive control (local -> Indonesian): P(English), correctly translated words
4. similarity gap: how much closer the word's hidden state is to its
   Indonesian than to its English translation (each above an unrelated-word
   baseline), all words

The three probability strips share one log color scale; the gap has its own
diverging scale (blue: closer to Indonesian, orange: closer to English, the
project's colors from rq3.figure). Probabilities are pooled over the ten
languages; layers are read from the data.

Layers before the first decodable one (rq1.analysis.decodable_from: the
English answer's median rank stays below 1,000 from there on) are hatched on
the probability strips as not decodable with the logit lens; the similarity
strip does not use the lens and is not hatched. The brackets above mark where
English rises in the control (first decodable layer up to the layer before
the target overtakes English) and where the answer forms (from that layer on).
The note under each panel gives how often Indonesian ranks first in the
decodable layers and at how many layers the similarity gap's 95% interval is
above zero. Every number comes from the result files; nothing is typed in.

Saved as results/rq1/figures/rq1_layers.pdf (rq1_layers_strips.pdf for the
strip version; embedded TrueType fonts, as ACL requires) and .png. Needs
matplotlib and pandas.
"""

import argparse
import os
import textwrap

import numpy as np
import pandas as pd

from rq1 import FILES, MODELS
from rq1.analysis import ALL, DECODABLE_RANK, first_stable_layer

RESULTS = "results/rq1"
OUT = os.path.join(RESULTS, "figures", "rq1_layers")
WIDTHS = {"page": 6.3, "column": 7.7 / 2.54}   # inches: ACL two-column text, one column
PRINT_STYLE = {"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 7,
               "pdf.fonttype": 42, "ps.fonttype": 42}
INK, MUTED, GRID = "#0b0b0b", "#5f5e5b", "#c2c2c2"
INDONESIAN, ENGLISH, NEUTRAL = "#2a78d6", "#eb6834", "#efefef"   # rq3.figure's pair, gray midpoint
P_MIN = 1e-5   # bottom of the shared probability scale; lower values show as its lightest color
ROWS = ("Main: P(English)", "Main: P(Indonesian)", "Control: P(English)", "Similarity: Ind − Eng")
SHORT_ROWS = ("Main P(Eng)", "Main P(Ind)", "Control P(Eng)", "Sim. Ind − Eng")
NAMES = {spec["slug"]: spec["id"].split("/")[-1] for spec in MODELS.values()}


def load_panel(out_dir):
    """The four signals and the derived marks for one model, or None if a file is missing."""
    paths = {name: os.path.join(out_dir, FILES[name]) for name in ("curves", "ranks", "similarity_gap")}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        print(f"Skipping {out_dir}: missing {', '.join(os.path.basename(p) for p in missing)}")
        return None
    curves = pd.read_csv(paths["curves"], keep_default_na=False)
    ranks = pd.read_csv(paths["ranks"], keep_default_na=False)
    gaps = pd.read_csv(paths["similarity_gap"], keep_default_na=False)

    def curve(experiment, subset, column):
        c = curves[(curves["experiment"] == experiment) & (curves["subset"] == subset) & (curves["lang"] == ALL)]
        return c.set_index("layer")[column].astype(float).sort_index()

    main_eng, main_ind = curve("main", "correct", "p_eng"), curve("main", "correct", "p_ind")
    control_eng, control_ind = curve("control", "correct", "p_eng"), curve("control", "correct", "p_ind")
    if control_eng.empty:
        print(f"Skipping {out_dir}: no positive-control curves")
        return None
    g = gaps[(gaps["subset"] == ALL) & (gaps["lang"] == ALL) & (gaps["layer"] != "mid")].copy()
    g["layer"] = g["layer"].astype(int)
    g = g.set_index("layer").sort_index()
    r_main = ranks[(ranks["experiment"] == "main") & (ranks["lang"] == ALL)]
    correct = r_main[r_main["subset"] == "correct"].set_index("layer").sort_index()
    every = r_main[r_main["subset"] == ALL].set_index("layer").sort_index()

    layers = main_eng.index.to_numpy()
    decodable = first_stable_layer(correct["median_rank_eng"].astype(float) < DECODABLE_RANK)
    later = control_ind.index >= decodable
    overtakes = control_ind[later] > control_eng[later]
    crossover = first_stable_layer(overtakes) if overtakes.any() else int(layers[-1])
    ind_first = every.loc[every.index >= decodable, "ind_first"].astype(float)
    above = (g["diff_low"].astype(float) > 0)
    return {"name": NAMES.get(os.path.basename(out_dir), os.path.basename(out_dir)), "layers": layers,
            "rows": [main_eng.to_numpy(), main_ind.to_numpy(), control_eng.to_numpy(), g["diff"].astype(float).to_numpy()],
            "decodable": decodable, "crossover": crossover,
            "ind_first_max": float(ind_first.max()), "ind_first_mean": float(ind_first.mean()),
            "gap_above": int(above.sum()), "n_layers": len(g)}


def draw_panel(ax, panel, prob_norm, gap_norm, prob_cmap, gap_cmap, compact=False):
    """One model: a header row of layer blocks over four signal strips."""
    from matplotlib.patches import Rectangle

    layers, n = panel["layers"], len(panel["layers"])
    for row, values in enumerate(panel["rows"]):
        y = row + 1
        cmap, norm = (gap_cmap, gap_norm) if row == 3 else (prob_cmap, prob_norm)
        shown = values if row == 3 else np.clip(values, P_MIN, None)
        for x, v in zip(layers, shown):
            ax.add_patch(Rectangle((x, y + 0.08), 0.92, 0.84, facecolor=cmap(norm(v)), linewidth=0))
    for x in layers:   # the layer stack itself
        ax.add_patch(Rectangle((x, 0.15), 0.92, 0.7, facecolor="white", edgecolor=GRID, linewidth=0.5))
    for x in layers[::6]:
        ax.text(x + 0.46, 0.5, str(x), ha="center", va="center", fontsize=5.5, color=MUTED)
    ax.text(n + 0.3, 0.5, "→ output", ha="left", va="center", fontsize=6, color=MUTED)

    # Not decodable with the logit lens: hatched on the three probability strips only.
    d = panel["decodable"]
    ax.add_patch(Rectangle((0, 1.08), d - 0.08, 2.84, facecolor="white", alpha=0.55, edgecolor=MUTED,
                           hatch="////", linewidth=0.4))
    label = "not decodable\nwith the logit lens" if compact else "not decodable with the logit lens"
    ax.text(d / 2, 2.5, label, ha="center", va="center", fontsize=6 if compact else 6.5,
            color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})

    def bracket(x0, x1, label, side):
        # In a column the brackets are narrow: the first label ends at its bracket's right
        # end and the second starts at its left end, so they never overlap.
        y = -0.25
        ax.plot([x0, x0, x1, x1], [y + 0.12, y, y, y + 0.12], color=INK, linewidth=0.6, clip_on=False)
        x, ha = ((x1, "right") if side == "first" else (x0, "left")) if compact else ((x0 + x1) / 2, "center")
        ax.text(x, y - 0.08, label, ha=ha, va="bottom", fontsize=5.5 if compact else 6, color=INK)

    c, last = panel["crossover"], layers[-1]
    if c > d:
        bracket(d, c - 0.08, f"English\nrises {d}–{c - 1}" if compact else
                f"English rises\n(layers {d}–{c - 1})", "first")
    bracket(c, n - 0.08, f"answer\nforms {c}–{last}" if compact else f"answer forms\n({c}–{last})", "second")

    ax.set_xlim(-0.2, n)
    ax.set_ylim(5, -1.35)
    ax.set_yticks([0.5, 1.5, 2.5, 3.5, 4.5], ["input → layer", *(SHORT_ROWS if compact else ROWS)])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(panel["name"], loc="left", fontsize=7.5, fontweight="bold", color=INK, pad=2)
    note = (f"From layer {d} on, Indonesian ranks first for at most {100 * panel['ind_first_max']:.1f}% of words "
            f"(mean {100 * panel['ind_first_mean']:.1f}%). The similarity gap's 95% interval is above 0 "
            f"at {panel['gap_above']} of {panel['n_layers']} layers.")
    ax.text(0, 5.2, textwrap.fill(note, 48 if compact else 120), ha="left", va="top", fontsize=6, color=MUTED, transform=ax.transData)


# --- network diagram (default) --------------------------------------------------------------

BLOCKS = 8
FORMS = (("local", "local form", "#8a8782"), ("indonesian", "Indonesian", INDONESIAN),
         ("english", "English", ENGLISH))
SHORT_FORMS = {"local": "local", "indonesian": "Ind.", "english": "Eng."}
PATCHSCOPE_FILE = "early_patchscope.csv"   # rq1.early, the notebooks' Cell 10
RETRIEVAL_FILE = "early_retrieval_summary.csv"
PATCHING_FILE = "early_patching.csv"


def transfer_layer(patch):
    """Last patched layer at which both unrelated conditions keep the answer for under half the words.

    patch: per layer (index) and condition (columns), the share of words still
    translated correctly. After this layer the word has already been read by the
    answer position, so swapping its state no longer tests anything.
    """
    unrelated = patch[[c for c in ("unrelated_indonesian", "unrelated_english") if c in patch]].max(axis=1)
    last = int(unrelated.index[0])
    for layer, broken in (unrelated < 0.5).items():
        if not broken:
            break
        last = int(layer)
    return last


def load_patching(out_dir, blocks):
    """Per block, the share of words still correct with the Indonesian / English state swapped in.

    Only layers up to transfer_layer count; blocks wholly after it are NaN.
    None if the patching run is missing.
    """
    path = os.path.join(out_dir, PATCHING_FILE)
    if not os.path.exists(path):
        return None
    patch = pd.read_csv(path).groupby(["layer", "condition"])["still_correct"].mean().unstack()
    last = transfer_layer(patch)
    early = patch[patch.index <= last]
    return {"indonesian": block_means(early["indonesian"], blocks), "english": block_means(early["english"], blocks),
            "last": last}


def layer_blocks(n_layers, n_blocks=BLOCKS):
    """[(first, last)] layer ranges covering 0 .. n_layers in n_blocks near-equal blocks."""
    edges = np.linspace(0, n_layers + 1, n_blocks + 1).round().astype(int)
    return [(int(a), int(b) - 1) for a, b in zip(edges[:-1], edges[1:])]


def block_means(series, blocks):
    """Mean of a per-layer Series over each block's layers that it has (NaN if none)."""
    return np.array([series[(series.index >= a) & (series.index <= b)].mean() for a, b in blocks])


def load_network(out_dir):
    """Node values, rings and decodable layer for one model, or None if its files are missing."""
    paths = {name: os.path.join(out_dir, FILES[name]) for name in ("curves", "ranks")}
    if any(not os.path.exists(p) for p in paths.values()):
        print(f"Skipping {out_dir}: run the analysis (Cell 8) first")
        return None
    curves = pd.read_csv(paths["curves"], keep_default_na=False)
    ranks = pd.read_csv(paths["ranks"], keep_default_na=False)
    main = curves[(curves["experiment"] == "main") & (curves["subset"] == "correct") & (curves["lang"] == ALL)]
    p_eng = main.set_index("layer")["p_eng"].astype(float).sort_index()
    r = ranks[(ranks["experiment"] == "main") & (ranks["subset"] == "correct") & (ranks["lang"] == ALL)]
    decodable = first_stable_layer(r.set_index("layer")["median_rank_eng"].astype(float).sort_index()
                                   < DECODABLE_RANK)
    n_layers = int(p_eng.index.max())
    blocks = layer_blocks(n_layers)

    retrieval_path = os.path.join(out_dir, RETRIEVAL_FILE)
    scope_path = os.path.join(out_dir, PATCHSCOPE_FILE)
    gap_path = os.path.join(out_dir, FILES["similarity_gap"])
    if os.path.exists(retrieval_path):
        ret = pd.read_csv(retrieval_path).set_index("layer").sort_index()
        values = {"indonesian": block_means(ret["top1_ind"].astype(float), blocks),
                  "english": block_means(ret["top1_eng"].astype(float), blocks)}
        source = "retrieval"   # raw shares; network_figure puts all panels on one scale
    elif os.path.exists(scope_path):
        scope = pd.read_csv(scope_path, keep_default_na=False)
        shares = pd.crosstab(scope["layer"].astype(int), scope["decoded_as"], normalize="index")
        values = {form: block_means(shares[form] if form in shares else shares.iloc[:, 0] * 0, blocks)
                  for form, _, _ in FORMS}
        source = "patchscope"
    elif os.path.exists(gap_path):
        gaps = pd.read_csv(gap_path, keep_default_na=False)
        g = gaps[(gaps["subset"] == ALL) & (gaps["lang"] == ALL) & (gaps["layer"] != "mid")].copy()
        g = g.assign(layer=g["layer"].astype(int)).set_index("layer").sort_index()
        raw = {form: np.clip(block_means(g[f"gap_{form[:3]}"].astype(float), blocks), 0, None)
               for form in ("indonesian", "english")}
        top = max(float(np.nanmax(v)) for v in raw.values()) or 1.0
        values = {form: v / top for form, v in raw.items()}
        source = "similarity"
    else:
        print(f"Skipping {out_dir}: needs {PATCHSCOPE_FILE} (Cell 10) or similarity_gap.csv (Cells 7-8)")
        return None
    rings = np.array([p_eng[(p_eng.index >= max(a, decodable)) & (p_eng.index <= b)].mean()
                      if b >= decodable else np.nan for a, b in blocks])
    return {"name": NAMES.get(os.path.basename(out_dir), os.path.basename(out_dir)), "n_layers": n_layers,
            "blocks": blocks, "values": values, "rings": rings, "decodable": decodable, "source": source,
            "raw": {k: v.copy() for k, v in values.items()},
            "patch": load_patching(out_dir, blocks) if source == "retrieval" else None}


def draw_network(ax, panel, compact=False):
    """One model's network diagram on an axis with equal aspect."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, FancyBboxPatch

    blocks, d = panel["blocks"], panel["decodable"]
    forms = [f for f in FORMS if f[0] in panel["values"]]
    vals = np.nan_to_num(np.stack([panel["values"][f[0]] for f in forms]))   # (forms, blocks)
    xs = np.arange(len(blocks)) + 1.0
    ys = np.arange(len(forms))[::-1].astype(float)                          # first form on top
    top, mid = ys[0], ys.mean()
    fs = 5.3 if compact else 6

    for x, (a, b) in zip(xs, blocks):   # the layer blocks
        hidden = b < d
        ax.add_patch(FancyBboxPatch((x - 0.3, -0.45), 0.6, top + 0.9, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="#f4f4f4" if hidden else "#fbfbfb", ec="#d9d9d9", lw=0.6,
                                    hatch="////" if hidden else None, zorder=0))
        ax.text(x, top + 0.62, f"{a}–{b}", ha="center", va="bottom", fontsize=fs - 0.4, color=MUTED)

    strongest = vals.argmax(axis=0)
    for k in range(len(blocks) - 1):   # every node to every node of the next block
        for i in range(len(forms)):
            for j in range(len(forms)):
                w = np.sqrt(vals[i, k] * vals[j, k + 1])
                path = i == strongest[k] and j == strongest[k + 1]
                ax.plot([xs[k], xs[k + 1]], [ys[i], ys[j]], color=INK if path else "#9b9b9b",
                        lw=2.0 if path else 0.3 + 1.2 * w, alpha=1.0 if path else 0.12 + 0.5 * w,
                        zorder=1, solid_capstyle="round")
    x_in, x_out = (-1.05 if compact else -0.75), xs[-1] + 1.0
    ends = ("input", "output") if compact else ("input:\nlocal word", "output:\nEnglish word")
    for x, label in zip((x_in, x_out), ends):
        ax.add_patch(Circle((x, mid), 0.17, fc="white", ec=INK, lw=1.0, zorder=3))
        ax.text(x, mid - 0.3, label, ha="center", va="top", fontsize=fs, color=INK, linespacing=1.0)
    for y in ys:
        ax.plot([x_in, xs[0]], [mid, y], color="#9b9b9b", lw=0.4, alpha=0.5, zorder=1)
        ax.plot([xs[-1], x_out], [y, mid], color="#9b9b9b", lw=0.4, alpha=0.5, zorder=1)

    for r, (form, label, color) in enumerate(forms):   # nodes
        cmap = LinearSegmentedColormap.from_list(form, ["#ffffff", color])
        for k, x in enumerate(xs):
            v = float(vals[r, k])
            ax.add_patch(Circle((x, ys[r]), 0.1 + 0.12 * np.sqrt(v), fc=cmap(0.1 + 0.9 * v), ec=color,
                                lw=0.8, zorder=4))
            if panel["source"] == "retrieval":   # the measured share above the node
                ax.text(x, ys[r] + 0.25, f"{100 * panel['raw'][form][k]:.0f}%", ha="center", va="bottom",
                        fontsize=fs - 1.0, color=color, zorder=5,
                        bbox={"fc": "white", "ec": "none", "pad": 0.3, "alpha": 0.85})
        ax.text(0.62, ys[r], SHORT_FORMS[form] if compact else label, ha="right", va="center", fontsize=fs, color=color, weight="bold",
                bbox={"fc": "white", "ec": "none", "pad": 0.4}, zorder=5)
    y_eng = ys[[f[0] for f in forms].index("english")]
    for k, p in enumerate(panel["rings"]):   # logit lens, where it can decode
        if not np.isnan(p):
            ax.add_patch(Circle((xs[k], y_eng), 0.3, fc="none", ec=ENGLISH, lw=0.6 + 4 * p, alpha=0.8, zorder=3))

    patch = panel.get("patch")
    if patch is not None:   # causal patching under each block
        for k, x in enumerate(xs):
            pi, pe = patch["indonesian"][k], patch["english"][k]
            if np.isnan(pi):
                ax.text(x, -0.52, "word\nalready read", ha="center", va="top", fontsize=fs - 1.2, color=MUTED,
                        linespacing=0.95)
                continue
            ax.text(x, -0.52, f"{100 * pi:.0f}%", ha="center", va="top", fontsize=fs - 0.6, color=INDONESIAN,
                    weight="bold" if pi > pe else "normal")
            ax.text(x, -0.74, f"{100 * pe:.0f}%", ha="center", va="top", fontsize=fs - 0.6, color=ENGLISH,
                    weight="bold" if pe > pi else "normal")
        ax.text(0.62, -0.68, "swap keeps\nanswer", ha="right", va="center", fontsize=fs - 0.8, color=INK,
                linespacing=0.95)
    first = next((k for k, (a, b) in enumerate(blocks) if b >= d), len(blocks))
    y = -1.12 if patch is not None else -0.72
    if first > 0:
        ax.plot([xs[0] - 0.3, xs[first - 1] + 0.3], [y, y], color=MUTED, lw=0.8)
        ax.text((xs[0] + xs[first - 1]) / 2, y - 0.12, "not decodable with the logit lens", ha="center",
                va="top", fontsize=fs, color=MUTED)
    if first < len(blocks):
        ax.plot([xs[first] - 0.3, xs[-1] + 0.3], [y, y], color=ENGLISH, lw=0.8)
        ax.text((xs[first] + xs[-1]) / 2, y - 0.12, f"logit lens decodes\nfrom layer {d}", ha="center",
                va="top", fontsize=fs, color=ENGLISH, linespacing=1.0)
    ax.set_title(f"{panel['name']} ({panel['n_layers']} layers in {len(blocks)} blocks)", loc="left",
                 fontsize=fs + 1.5, weight="bold", color=INK)
    ax.set_xlim(x_in - 0.7, x_out + 0.7)
    ax.set_ylim(-1.8 if patch is not None else -1.35, top + 1.0)
    ax.set_aspect("equal")
    ax.axis("off")


def network_figure(args):
    import matplotlib.pyplot as plt

    folders = [os.path.join(args.results, spec["slug"]) for spec in MODELS.values()]
    panels = [p for p in (load_network(f) for f in folders if os.path.isdir(f)) if p]
    if not panels:
        raise SystemExit("No model has analyzed results yet (Cell 8, and Cell 10 for Patchscope).")
    compact = args.width == "column"
    retrieval = [p for p in panels if p["source"] == "retrieval"]
    if retrieval:   # one scale for every retrieval panel, so the models can be compared
        top = max(float(np.nanmax(v)) for p in retrieval for v in p["raw"].values()) or 1.0
        for p in retrieval:
            p["values"] = {k: v / top for k, v in p["raw"].items()}
    sources = {p["source"] for p in panels}
    node = ("nodes: share of words whose hidden state is nearest to that translation among 150 (retrieval, block mean)"
            if sources == {"retrieval"}
            else "node size and colour: share of the block's Patchscope read-outs as that form" if sources == {"patchscope"}
            else "node size and colour: similarity to each translation above an unrelated-word baseline"
            if sources == {"similarity"} else "nodes: retrieval, Patchscope or similarity (see panel)")
    path = "bold path: nearer translation per block" if sources == {"retrieval"} else "bold path: strongest form per block"
    swap = ("  ·  under each block: answer still correct after swapping in the Indonesian (blue) or English (orange) "
            "state (causal patching)" if any(p.get("patch") for p in panels) else "")
    legend = f"{node}  ·  {path}{swap}  ·  orange ring: logit-lens P(English)"
    width = WIDTHS[args.width]
    with plt.rc_context(PRINT_STYLE):
        # Each panel is drawn at equal aspect, so its height follows from its data ranges.
        rows_per_panel = max(len(p["values"]) for p in panels)
        x_range = BLOCKS + 1.0 + 0.7 + (1.05 if compact else 0.75) + 0.7
        extra = 0.45 if any(p.get("patch") for p in panels) else 0.0
        panel_height = width * (rows_per_panel - 1 + 2.35 + extra) / x_range + 0.25
        footer = 0.55 if compact else 0.35
        height = len(panels) * panel_height + footer + 0.25
        fig, axes = plt.subplots(len(panels), 1, figsize=(width, height), squeeze=False)
        for ax, panel in zip(axes[:, 0], panels):
            draw_network(ax, panel, compact)
        fig.text(0.5, 0.01, textwrap.fill(legend, 70 if compact else 140), ha="center", va="bottom",
                 fontsize=5.3 if compact else 5.8, color=MUTED)
        fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.3 / height, bottom=footer / height, hspace=0.18)
        save(fig, args.out, len(panels))


def save(fig, out, n_panels):
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out + ".pdf", metadata={"CreationDate": None})
    fig.savefig(out + ".png", dpi=300)
    plt.close(fig)
    print(f"Wrote {out}.pdf and {out}.png ({n_panels} model panel(s))")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the main RQ1 figure from results/rq1/<model>/.")
    parser.add_argument("--style", choices=("network", "strips"), default="network")
    parser.add_argument("--width", choices=WIDTHS, default="page")
    parser.add_argument("--results", default=RESULTS)
    parser.add_argument("--out", default=None, help="output path without extension")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = OUT if args.style == "network" else OUT + "_strips"
    (network_figure if args.style == "network" else strips_figure)(args)


# --- strip version -----------------------------------------------------------------------------

def strips_figure(args):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

    folders = [os.path.join(args.results, spec["slug"]) for spec in MODELS.values()]
    panels = [p for p in (load_panel(f) for f in folders if os.path.isdir(f)) if p]
    if not panels:
        raise SystemExit("No model has main, control and similarity results analyzed yet.")

    probs = np.concatenate([np.concatenate(p["rows"][:3]) for p in panels])
    gaps = np.concatenate([p["rows"][3] for p in panels])
    prob_norm = LogNorm(vmin=P_MIN, vmax=max(float(probs.max()), P_MIN * 10))
    reach = float(np.abs(gaps).max()) or 1.0
    gap_norm = TwoSlopeNorm(vmin=-reach, vcenter=0.0, vmax=reach)
    prob_cmap = LinearSegmentedColormap.from_list("prob", ["#f7f7f7", "#9a9894", "#0b0b0b"])
    gap_cmap = LinearSegmentedColormap.from_list("gap", [ENGLISH, NEUTRAL, INDONESIAN])

    width = WIDTHS[args.width]
    with plt.rc_context(PRINT_STYLE):
        compact = args.width == "column"
        bars = 2 if compact else 1   # colorbar rows: stacked in a column, side by side on a page
        fig = plt.figure(figsize=(width, (2.15 if compact else 1.65) * len(panels) + 0.45 * bars))
        grid = fig.add_gridspec(len(panels) + bars, 3 - bars,
                                height_ratios=[*[1] * len(panels), *[0.09 if compact else 0.08] * bars],
                                hspace=0.95 if compact else 0.65, wspace=0.35, left=0.27 if compact else 0.18,
                                right=0.86 if compact else 0.93, top=0.95, bottom=0.06 if compact else 0.1)
        for i, panel in enumerate(panels):
            draw_panel(fig.add_subplot(grid[i, :]), panel, prob_norm, gap_norm, prob_cmap, gap_cmap, compact)
        labels = (("Probability, strips 1–3 (log)", "Ind − Eng: ← English | Indonesian →")
                  if compact else ("Probability (log scale), strips 1–3",
                                   "Similarity gap: ← closer to English | closer to Indonesian →"))
        for k, (cmap, norm, label) in enumerate(((prob_cmap, prob_norm, labels[0]),
                                                 (gap_cmap, gap_norm, labels[1]))):
            cax = fig.add_subplot(grid[len(panels) + k, 0] if compact else grid[-1, k])
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
            bar.set_label(label, fontsize=6)
            bar.ax.tick_params(labelsize=5.5, length=2)
            bar.outline.set_linewidth(0.4)
        save(fig, args.out, len(panels))


if __name__ == "__main__":
    main()
