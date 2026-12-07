"""RQ2's figures: the pooled effect per group, and the shared-word effect per
language against its unmasked chrF++.

    python3 -m rq2.figures

Reads results/rq2/masking.csv (neighbor.stats masking) and writes PNG (300 dpi)
and PDF versions to results/rq2/figures/.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neighbor.stats import rank_correlation

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"shared": "#257de0", "near_cognate": "#f47230", "local_only": "#00b894"}
NAME = {"shared": "Shared", "near_cognate": "Near-cognate", "local_only": "Local-only"}
plt.rcParams.update({"axes.unicode_minus": True, "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 13, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": INK2, "axes.linewidth": 0.8})
rows = list(csv.DictReader(open("results/rq2/masking.csv")))
f = lambda r, k: float(r[k])
OUT = Path("results/rq2/figures")
OUT.mkdir(parents=True, exist_ok=True)
out = f"{OUT}/"

def style(ax):
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0)

# Figure 1: pooled effect per group
fig, ax = plt.subplots(figsize=(6.4, 3.2))
groups = ["shared", "near_cognate", "local_only"]
pooled = {r["group"]: r for r in rows if r["language"] == "all"}
for y, g in enumerate(reversed(groups)):
    r = pooled[g]
    e, lo, hi = f(r, "effect"), f(r, "effect low"), f(r, "effect high")
    ax.plot([lo, hi], [y, y], color=COLOR[g], lw=2.5, solid_capstyle="round")
    ax.scatter([e], [y], s=110, color=COLOR[g], edgecolor="white", linewidth=2, zorder=3)
    ax.text(hi + 0.08 if e >= 0 else lo - 0.08, y, f"{e:+.2f}".replace("-", "−"), va="center",
            ha="left" if e >= 0 else "right", fontsize=13, color=INK, fontweight="bold")
ax.axvline(0, color=INK2, lw=1, ls=(0, (3, 3)))
ax.text(0.05, 2.55, "no difference from control", ha="left", va="bottom", fontsize=10, color=INK2)
ax.set_yticks(range(3)); ax.set_yticklabels([NAME[g] for g in reversed(groups)], fontsize=13, color=INK)
ax.set_xlim(-1.9, 1.9); ax.set_ylim(-0.5, 3.1)
ax.set_xlabel("Extra chrF++ drop vs. matched control (95% CI)")
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); style(ax)
fig.tight_layout(); fig.savefig(out + "rq2_effect_by_group.png", dpi=300); fig.savefig(out + "rq2_effect_by_group.pdf")

# Figure 2: shared-word effect vs baseline, per language
fig, ax = plt.subplots(figsize=(6.4, 4.4))
sh = [r for r in rows if r["group"] == "shared" and r["language"] != "all"]
x = [f(r, "baseline") for r in sh]; y = [f(r, "effect") for r in sh]
for r in sh:
    ax.plot([f(r, "baseline")] * 2, [f(r, "effect low"), f(r, "effect high")], color="#b6d5f8", lw=2, zorder=1,
            solid_capstyle="round")
ax.scatter(x, y, s=80, color=COLOR["shared"], edgecolor="white", linewidth=2, zorder=3)
nudge = {"javanese": (6, -12), "sundanese": (6, 6), "minangkabau": (8, 6), "banjarese": (-8, -16),
         "balinese": (6, 4), "toba_batak": (6, -12), "acehnese": (6, 4), "ngaju": (-6, -14),
         "madurese": (6, 4), "buginese": (6, 4)}
for r in sh:
    dx, dy = nudge.get(r["language"], (6, 4))
    ax.annotate(r["language"].replace("_", " ").title(), (f(r, "baseline"), f(r, "effect")),
                xytext=(dx, dy), textcoords="offset points", fontsize=10.5, color=INK,
                ha="left" if dx > 0 else "right")
estimate = rank_correlation(x, y)
rho, p = estimate.value, estimate.p
ax.text(0.98, 0.97, f"Spearman ρ = {rho:.2f}, p = {p:.3f}".replace("-", "−"), transform=ax.transAxes, ha="right", va="top",
        fontsize=11.5, color=INK)
ax.axhline(0, color=INK2, lw=1, ls=(0, (3, 3)))
ax.set_xlabel("Baseline chrF++ (how well the model translates the language)")
ax.set_ylabel("Shared-word effect (chrF++)")
ax.set_xlim(20, 50)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
fig.tight_layout(); fig.savefig(out + "rq2_effect_vs_baseline.png", dpi=300); fig.savefig(out + "rq2_effect_vs_baseline.pdf")
print(f"wrote {OUT}/rq2_effect_by_group.(png|pdf) and rq2_effect_vs_baseline.(png|pdf)")
