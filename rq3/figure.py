"""Figure: flip rates per language and version, for the paper.

Run from the repo root after rq3.analyze: python3 -m rq3.figure
For the second model: python3 -m rq3.figure --model qwen3-4b, which reads and
writes results/rq3/qwen3-4b/ (rq3.results_dir). With --combined it draws both
models side by side on one scale, two columns wide (16 cm), as
results/rq3/flip_rates_models.pdf and .png, for the paper.

Reads results/rq3/flip_rates.csv (the primary flip definition) and draws, for
each language and for all five together, the share of counted sentences whose
translation flipped: the original, with Indonesian substitutes and with
English ones. Each bar carries a 95% Wilson interval of its own. The
Indonesian-English comparison itself is paired (exact McNemar, in
repairs.csv), which per-bar intervals do not show.

The figure is drawn at its printed size, one ACL column wide with 8 pt text, in
the style of the EDA figures (eda/eda.py). It is saved as
results/rq3/flip_rates.pdf, with embedded TrueType fonts as ACL requires, and
as a .png. Needs matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from neighbor.stats import wilson
from neighbor.translation import DEFAULT_MODEL, MODELS
from rq3 import LANGUAGES, results_dir
from rq3.flips import PRIMARY

RATES = Path("results/rq3/flip_rates.csv")
OUT = Path("results/rq3/flip_rates")
COMBINED_OUT = Path("results/rq3/flip_rates_models")
MODEL_NAMES = {"gemma-4-e4b": "Gemma 4 E4B", "qwen3-4b": "Qwen3-4B-Base"}   # panel order
POOLED = "all"
CONDITIONS = ("original", "indonesian", "english")
NAMES = {"original": "Original", "indonesian": "Indonesian", "english": "English"}
ROW_NAMES = {"minangkabau": "Minangkabau", "balinese": "Balinese", "ngaju": "Ngaju",
             "toba_batak": "Toba Batak", "buginese": "Buginese", POOLED: "All five"}
# The substitutions take the blue and orange of the EDA figures (eda/eda.py),
# from the dataviz skill's categorical palette. Its validator passes the pair
# (CVD and normal-vision separation, contrast). The original is a
# de-emphasis gray, darkened to clear 3:1 contrast on white.
COLORS = {"original": "#878581", "indonesian": "#2a78d6", "english": "#eb6834"}
INK = "#0b0b0b"
GRID = "#e7e7e7"

# As in eda/eda.py: one ACL column (7.7 cm) wide, 8 pt text, embedded fonts.
COLUMN_WIDTH = 7.7 / 2.54   # inches
TEXT_WIDTH = 16.0 / 2.54    # both columns, for a figure* spanning the page
PRINT_STYLE = {
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42,
}
BAR = 0.24      # bar thickness, in row units
STEP = 0.27     # distance between bars in a row; the difference is the white gap
POOLED_GAP = 0.45


def load(path: Path = RATES, definition: str = PRIMARY) -> dict[tuple[str, str], tuple[int, int]]:
    """(flips, sentences) for each (language, condition), "all" included."""
    with open(path, newline="") as f:
        return {(r["language"], r["condition"]): (int(r["flips"]), int(r["sentences"]))
                for r in csv.DictReader(f) if r["definition"] == definition}


def x_limit(counts: dict[tuple[str, str], tuple[int, int]]) -> int:
    """The axis end in percent: 50, or the next multiple of 10 above the widest interval."""
    highest = max(100 * wilson(flips, n)[1] for flips, n in counts.values())
    return max(50, 10 * math.ceil(highest / 10))


def draw_panel(ax, counts: dict[tuple[str, str], tuple[int, int]], limit: int, legend: bool = True) -> None:
    """Draw one model's bars and intervals on ``ax``, with an axis from 0 to ``limit`` percent."""
    rows = [*LANGUAGES, POOLED]
    centres = [i + (POOLED_GAP if row == POOLED else 0) for i, row in enumerate(rows)]
    for k, condition in enumerate(CONDITIONS):
        for row, centre in zip(rows, centres):
            flips, n = counts[row, condition]
            rate = 100 * flips / n
            low, high = (100 * v for v in wilson(flips, n))
            y = centre + (k - 1) * STEP
            ax.barh(y, rate, BAR, color=COLORS[condition], linewidth=0,
                    label=NAMES[condition] if legend and row == rows[0] else None)
            ax.errorbar(rate, y, xerr=[[rate - low], [high - rate]], fmt="none",
                        ecolor=INK, elinewidth=0.6, capsize=1.2, capthick=0.6)

    ax.set_yticks(centres, [ROW_NAMES[row] for row in rows])
    if not ax.yaxis_inverted():
        ax.invert_yaxis()   # closest to Indonesian at the top, all five at the bottom
    ax.set_xlim(0, limit)
    ax.set_xticks(range(0, limit + 1, 10), [f"{x}%" for x in range(0, limit + 1, 10)])
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", color="#c2c2c2")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    # No value labels: at this size the bars sit closer than a line of
    # text, so the pooled rates go in the caption and the text instead.


def _legend(fig) -> None:
    fig.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1, columnspacing=1.2, borderaxespad=0.2)


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})   # same bytes on every run
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print(f"Wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")


def main() -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--combined", action="store_true",
                        help="both models side by side, two columns wide (results/rq3/flip_rates_models)")
    args = parser.parse_args()
    with plt.rc_context(PRINT_STYLE):
        if args.combined:
            counts = {model: load(results_dir(model) / RATES.name) for model in MODEL_NAMES}
            limit = max(x_limit(c) for c in counts.values())   # one scale, so the panels compare
            # Constrained layout places the legend, titles and shared label itself.
            # 2.2 in tall saves page space; any shorter and a language's bars touch.
            fig, axes = plt.subplots(1, len(counts), figsize=(TEXT_WIDTH, 2.2), sharey=True,
                                     layout="constrained")
            fig.get_layout_engine().set(w_pad=0.04, wspace=0.08)
            for i, (ax, (model, c)) in enumerate(zip(axes, counts.items())):
                draw_panel(ax, c, limit, legend=i == 0)
                ax.set_title(MODEL_NAMES[model], fontsize=8)
            fig.supxlabel("Sentences whose translation flipped", fontsize=8)
            fig.legend(ncol=3, frameon=False, loc="outside upper center",
                       handlelength=1, columnspacing=1.2)
            _save(fig, COMBINED_OUT)
        else:
            folder = results_dir(args.model)
            counts = load(folder / RATES.name)
            fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.6))
            draw_panel(ax, counts, x_limit(counts))
            ax.set_xlabel("Sentences whose translation flipped")
            _legend(fig)
            fig.tight_layout(rect=(0, 0, 1, 0.93))
            _save(fig, folder / OUT.name)
        plt.close(fig)


if __name__ == "__main__":
    main()
