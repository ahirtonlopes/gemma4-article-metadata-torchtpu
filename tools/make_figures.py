#!/usr/bin/env python3
"""Figures for the article, built from results/fair_round_warm.csv. Needs matplotlib and pandas."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent.parent
out = root / "docs" / "img"; out.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9a9993"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
df = pd.read_csv(root / "results" / "fair_round_warm.csv")


def base(w=7.2, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150, facecolor=BG); ax.set_facecolor(BG)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    return fig, ax


# 1. text vs image, quality per field (median of the six warm runs of each input)
fields = [("valid_json_rate", "valid JSON"), ("authors_f1", "authors"), ("affiliations_f1", "affiliations"),
          ("keywords_f1", "keywords"), ("abstract_sim", "abstract\nsimilarity"), ("doi_exact", "DOI\nexact")]
t, i = df[df["mode"] == "text"], df[df["mode"] == "image"]
fig, ax = base(7.4, 4.0); w = 0.38
for k, (c, lab) in enumerate(fields):
    for j, (d, col) in enumerate([(t, BLUE), (i, ORANGE)]):
        v = float(d[c].median()); x = k + (j - 0.5) * w
        ax.bar(x, v, width=w * 0.92, color=col, label=("first-page text" if j == 0 else "page image") if k == 0 else None)
        ax.text(x, v + 0.015, f"{v + 1e-9:.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(len(fields))); ax.set_xticklabels([l for _, l in fields], fontsize=9.5)
ax.set_ylim(0, 1.12); ax.set_ylabel("score (0 to 1)"); ax.legend(frameon=False, loc="upper right", fontsize=10)
ax.set_title("Reading the text layer beats reading the page image, field by field", loc="left", fontsize=12, color=INK)
fig.tight_layout(); fig.savefig(out / "p1_text_vs_image.png", facecolor=BG); plt.close(fig); print("wrote p1_text_vs_image.png")

# 2. wall time of every warm repetition
labels = {}
fig, ax = base(7.4, 4.0)
groups = [("text", True, "text\ncache on"), ("text", False, "text\ncache off"), ("image", True, "image\ncache on"), ("image", False, "image\ncache off")]
for k, (m, pc, lab) in enumerate(groups):
    d = df[(df["mode"] == m) & (df["prefix_caching"] == pc)].sort_values("rep")
    col = BLUE if m == "text" else ORANGE
    for j, v in enumerate(d["wall_s"]):
        x = k + (j - 1) * 0.12
        ax.plot([x], [v], "o", color=col, markersize=9, markeredgecolor=BG, markeredgewidth=2)
        if v > 60: ax.annotate(f"{v:.1f} s", (x, v), textcoords="offset points", xytext=(10, -3), fontsize=10, color=INK)
    med = d["wall_s"].median(); ax.plot([k - 0.28, k + 0.28], [med, med], color=MUTED, linewidth=1.2)
    labels[k] = f"{groups[k][2]}\nmedian {med:.1f} s"
ax.set_xticks(range(4)); ax.set_xticklabels([labels[k] for k in range(4)], fontsize=9.5)
ax.set_ylabel("seconds for 40 articles"); ax.set_ylim(0, 112)
ax.set_title("Same 40 articles, three runs each: text is steady, images stall now and then", loc="left", fontsize=11.5, color=INK)
fig.tight_layout(); fig.savefig(out / "p1_speed_runs.png", facecolor=BG); plt.close(fig); print("wrote p1_speed_runs.png")


# 3. long shared prefix: speed up, but quality drops (second full run, includes text_longprefix)
run2 = pd.read_csv(root / "results" / "fair_round_run2_longprefix.csv")
lp = run2[run2["mode"] == "text_longprefix"]
on, off = lp[lp["prefix_caching"] == True], lp[lp["prefix_caching"] == False]
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9), dpi=150, facecolor=BG)
ax = axs[0]; ax.set_facecolor(BG)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
for k, (d, col, lab) in enumerate([(on, ORANGE, "cache on"), (off, BLUE, "cache off")]):
    for j, v in enumerate(d.sort_values("rep")["wall_s"]):
        ax.plot([k + (j - 1) * 0.12], [v], "o", color=col, markersize=9, markeredgecolor=BG, markeredgewidth=2)
    med = d["wall_s"].median(); ax.plot([k - 0.27, k + 0.27], [med, med], color=MUTED, linewidth=1.2)
    ax.text(k, med + 1.3, f"median {med:.1f} s", ha="center", fontsize=9, color=INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["cache on", "cache off"]); ax.set_ylim(0, 36)
ax.set_title("Seconds for 40 articles", loc="left", fontsize=11, color=INK)
ax = axs[1]; ax.set_facecolor(BG)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
fl = [("title_exact", "title\nexact"), ("authors_f1", "authors\nF1"), ("doi_exact", "DOI\nexact")]
w = 0.36
for k, (c, lab) in enumerate(fl):
    for j, (d, col) in enumerate([(on, ORANGE), (off, BLUE)]):
        v = float(d[c].median()); x = k + (j - 0.5) * w
        ax.bar(x, v, width=w * 0.92, color=col, label=("cache on" if j == 0 else "cache off") if k == 0 else None)
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l in fl], fontsize=9.5); ax.set_ylim(0, 1.12)
ax.legend(frameon=False, loc="upper left", fontsize=9, bbox_to_anchor=(0.0, 1.0))
ax.set_title("Answer quality", loc="left", fontsize=11, color=INK)
fig.suptitle("Long shared prefix: caching is faster, and the answers get worse", x=0.02, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out / "p1_long_prefix.png", facecolor=BG); plt.close(fig); print("wrote p1_long_prefix.png")
