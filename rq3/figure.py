"""Figure: flip rates per language and version, for the paper.

Run from the repo root after rq3.analyze: python3 -m rq3.figure
For the second model: python3 -m rq3.figure --model qwen3-4b, which reads and
writes results/rq3/qwen3-4b/ (rq3.results_dir).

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


def main() -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    args = parser.parse_args()
    folder = results_dir(args.model)
    out = folder / OUT.name
    counts = load(folder / RATES.name)
    limit = x_limit(counts)
    rows = [*LANGUAGES, POOLED]
    with plt.rc_context(PRINT_STYLE):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.6))
        centres = [i + (POOLED_GAP if row == POOLED else 0) for i, row in enumerate(rows)]
        for k, condition in enumerate(CONDITIONS):
            for row, centre in zip(rows, centres):
                flips, n = counts[row, condition]
                rate = 100 * flips / n
                low, high = (100 * v for v in wilson(flips, n))
                y = centre + (k - 1) * STEP
                ax.barh(y, rate, BAR, color=COLORS[condition], linewidth=0,
                        label=NAMES[condition] if row == rows[0] else None)
                ax.errorbar(rate, y, xerr=[[rate - low], [high - rate]], fmt="none",
                            ecolor=INK, elinewidth=0.6, capsize=1.2, capthick=0.6)

        ax.set_yticks(centres, [ROW_NAMES[row] for row in rows])
        ax.invert_yaxis()   # closest to Indonesian at the top, all five at the bottom
        ax.set_xlim(0, limit)
        ax.set_xticks(range(0, limit + 1, 10), [f"{x}%" for x in range(0, limit + 1, 10)])
        ax.set_xlabel("Sentences whose translation flipped")
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", color="#c2c2c2")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        # No value labels: at this size the bars sit closer than a line of
        # text, so the pooled rates go in the caption and the text instead.
        fig.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                   handlelength=1, columnspacing=1.2, borderaxespad=0.2)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})   # same bytes on every run
        fig.savefig(out.with_suffix(".png"), dpi=300)
        plt.close(fig)
    print(f"Wrote {out.with_suffix('.pdf')} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
