#!/usr/bin/env python3
"""Process diagrams for the article (no data needed). Needs matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

root = Path(__file__).resolve().parent.parent
out = root / "docs" / "img"; out.mkdir(parents=True, exist_ok=True)
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9993"
TINT = {BLUE: "#e6effb", ORANGE: "#fcebe3", AQUA: "#e1f5ed", GRAY: "#efeeea"}
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})


def canvas(w, h, title=None):
    fig, ax = plt.subplots(figsize=(7.4, 7.4 * h / w), dpi=150, facecolor=BG)
    ax.set_facecolor(BG); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    if title: ax.text(1, h - 2.2, title, fontsize=12, color=INK, va="top")
    return fig, ax


def box(ax, x, y, w, h, text, color=BLUE, fs=9, bold=False, tc=INK, fill=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", linewidth=1.6,
                                edgecolor=color, facecolor=fill or TINT[color]))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=MUTED, label=None, lfs=8, lpos=(0, 1.8), style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11, color=color, linewidth=1.5,
                                 shrinkA=0, shrinkB=0))
    if label: ax.text((x1 + x2) / 2 + lpos[0], (y1 + y2) / 2 + lpos[1], label, ha="center", va="bottom", fontsize=lfs, color=MUTED)


def save(fig, name):
    fig.savefig(out / name, facecolor=BG, bbox_inches="tight", pad_inches=0.15); plt.close(fig); print("wrote", name)


# 1. pipeline
fig, ax = canvas(100, 54, "The whole experiment in one picture")
ax.text(1, 45.5, "GROUND TRUTH (what the answer should be)", fontsize=8.5, color=MUTED)
box(ax, 1, 33, 28, 10, "SciELO ArticleMeta API\nJATS XML, CC-BY, 2025+", GRAY)
box(ax, 36, 33, 36, 10, "Gold labels\ntitle, authors, affiliations,\nabstract, keywords, DOI", GRAY)
arrow(ax, 29, 38, 36, 38)
ax.text(1, 27.5, "THE MODEL (what Gemma 4 answers)", fontsize=8.5, color=MUTED)
xs = [1, 21, 41, 63]; ws = [17, 17, 19, 17]
box(ax, 1, 12, 17, 12, "PDF\nfirst page", BLUE)
box(ax, 22, 12, 19, 12, "text layer\n(6,000 chars)\nor PNG (130 dpi)", BLUE)
box(ax, 45, 12, 24, 12, "Gemma 4 E2B\nvLLM-TorchTPU\n+ JSON schema\n(Colab TPU v5e-1)", ORANGE, bold=True)
box(ax, 73, 12, 11, 12, "JSON\nanswer", BLUE)
arrow(ax, 18, 18, 22, 18); arrow(ax, 41, 18, 45, 18); arrow(ax, 69, 18, 73, 18)
box(ax, 88, 12, 11, 12, "Score\nper field", AQUA, bold=True)
arrow(ax, 84, 18, 88, 18)
arrow(ax, 72, 38, 93.5, 38, style="-"); arrow(ax, 93.5, 38, 93.5, 24)
ax.text(83, 39.2, "compare", fontsize=8, color=MUTED, ha="center")
ax.text(1, 6.5, "Output: valid JSON rate, authors/affiliations/keywords F1, abstract similarity, DOI, speed, cost.", fontsize=8.5, color=MUTED)
save(fig, "p1_pipeline.png")

# 2. Colab architecture
fig, ax = canvas(100, 40, "Why the notebook talks to the TPU through a server")
box(ax, 1, 13, 24, 18, "Colab notebook\nkernel\nPython 3.13\n\nnever imports torch", BLUE)
box(ax, 44, 13, 28, 18, "vLLM server process\nPython 3.12 virtualenv\nvllm-torchtpu 0.33.0\nxgrammar", ORANGE)
box(ax, 80, 13, 19, 18, "TPU v5e-1\n16 GB HBM\n\nonly one process\ncan own it", AQUA)
arrow(ax, 25, 24, 44, 24); ax.text(34.5, 25.3, "HTTP requests :8000", fontsize=8, color=MUTED, ha="center", va="bottom")
arrow(ax, 44, 20, 25, 20); ax.text(34.5, 18.7, "JSON answers", fontsize=8, color=MUTED, ha="center", va="top")
arrow(ax, 72, 22, 80, 22)
ax.text(1, 6, "Consequence: two notebooks cannot share one TPU session, and each fresh session repeats the install.", fontsize=8.5, color=MUTED)
save(fig, "p1_colab_architecture.png")

# 3. structured output (constrained decoding)
fig, ax = canvas(100, 44, "Structured output: the schema blocks tokens that would break it")
ax.text(1, 34, 'Model is writing:', fontsize=9, color=MUTED)
ax.text(1, 29.5, '{"title": "...", "language": "', fontsize=11, family="monospace", color=INK)
ax.text(1, 22, "Next token the model would like:", fontsize=9, color=MUTED)
toks = [("pt", True), ("en", True), ("es", True), ("português", False), ("fr", False), ("The", False)]
x = 1
for t, ok in toks:
    w = 4 + 1.9 * len(t)
    box(ax, x, 13, w, 6, t, AQUA if ok else ORANGE, fs=10, tc=INK)
    ax.text(x + w / 2, 10.3, "allowed" if ok else "blocked", fontsize=7.5, ha="center", color=AQUA if ok else ORANGE)
    x += w + 2.5
ax.text(1, 4, 'Schema says "language" must be one of pt, en, es. Only those tokens can be picked, so the output always parses.', fontsize=8.3, color=MUTED)
save(fig, "p1_structured_output.png")

# 4. worked example
fig, ax = canvas(100, 66, "One real article, field by field")
box(ax, 1, 8, 40, 50, "", GRAY)
ax.text(3, 56, "INPUT: first-page text", fontsize=9, color=MUTED, va="top")
lines = ["Repercussão da abdominoplastia nos", "relacionamentos interpessoais e na vida", "social de pacientes dos Serviços ...", "Repercussion of Abdominoplasty on ...",
         "Flávia Mesquita Soares1", "Luiz Eduardo Felipe Abla1", "José Octávio Gonçalves de Freitas1", "1Serviços Integrados de Cirurgia Plástica,", "Hospital Ipiranga, São Paulo, SP, Brasil.", "Palavras-chave ►abdominoplastia ...", "Resumo Introdução O aumento ..."]
for i, l in enumerate(lines): ax.text(3, 51.5 - i * 3.9, l, fontsize=7.4, family="monospace", color=INK, va="top")
arrow(ax, 41, 33, 51, 33)
ax.text(46, 35.2, "Gemma 4", fontsize=7, ha="center", color=MUTED)
box(ax, 51, 8, 48, 50, "", ORANGE)
ax.text(53, 56, "OUTPUT: JSON compared with the gold", fontsize=9, color=MUTED, va="top")
rows = [("title", "Repercussão da abdominoplastia ...", True), ("language", "pt", True), ("authors", "Soares, Abla, Freitas (3 of 3)", True),
        ("affiliations", "Serviços Integrados de Cirurgia ...", True), ("abstract", "\"Introduction The significant increase ...\"", False)]
for i, (k, v, ok) in enumerate(rows):
    y = 48.5 - i * 8.4
    ax.text(53, y, k, fontsize=8.3, family="monospace", color=INK, va="center", fontweight="bold")
    ax.text(53, y - 3.3, v, fontsize=7.0, family="monospace", color=MUTED, va="center")
    ax.text(96.5, y - 1, "OK" if ok else "WRONG", fontsize=8.5, ha="right", va="center", color=AQUA if ok else ORANGE, fontweight="bold")
ax.text(1, 3.2, "The abstract came back in English, but the instruction asks for the article's main language (Portuguese).", fontsize=8, color=ORANGE)
ax.text(1, 0.4, "The abstract score accepts either language, so this error is invisible in the numbers.", fontsize=8, color=MUTED)
save(fig, "p1_example_io.png")

# 5. prefix caching blocks
fig, ax = canvas(100, 56, "Why prefix caching did nothing at first: the cache works in blocks of 256 tokens")
sc = 94 / 1800
def row(y, label, prefix_tokens, total, cached_blocks):
    ax.text(1, y + 11.5, label, fontsize=9, color=INK)
    ax.add_patch(FancyBboxPatch((3, y), prefix_tokens * sc, 7, boxstyle="square,pad=0", linewidth=0, facecolor=ORANGE, alpha=0.9))
    ax.add_patch(FancyBboxPatch((3 + prefix_tokens * sc, y), (total - prefix_tokens) * sc, 7, boxstyle="square,pad=0", linewidth=0, facecolor=BLUE, alpha=0.75))
    for b in range(0, total // 256 + 1):
        xx = 3 + b * 256 * sc
        ax.plot([xx, xx], [y - 1.2, y + 8.2], color=INK, linewidth=0.8)
    for b in range(cached_blocks):
        ax.add_patch(FancyBboxPatch((3 + b * 256 * sc, y), 256 * sc, 7, boxstyle="square,pad=0", linewidth=2, edgecolor=AQUA, facecolor="none"))
    if prefix_tokens * sc > 20:
        ax.text(3 + prefix_tokens * sc / 2, y + 3.5, f"shared instruction\n~{prefix_tokens} tokens", fontsize=7.6, color="white", ha="center", va="center")
    else:
        ax.text(3, y - 3.6, f"orange: shared instruction, ~{prefix_tokens} tokens", fontsize=7.6, color=ORANGE, ha="left", va="center")
    ax.text(3 + (prefix_tokens + (total - prefix_tokens) / 2) * sc, y + 3.5, "article text (different every time)", fontsize=7.6, color="white", ha="center", va="center")
row(30, "Short instruction: the first 256-token block is mixed with the article, so nothing is shared", 150, 1064, 0)
row(10, "Long instruction: two full blocks are identical in every request, so they can be reused", 680, 1745, 2)
for b in range(8):
    ax.text(3 + b * 256 * sc, 4.7 if False else 5.6, "", fontsize=7)
ax.text(3, 2, "Orange = same in every request.  Blue = changes per article.  Green outline = blocks the cache can reuse.  Thin lines = 256-token block edges.", fontsize=7.3, color=MUTED)
save(fig, "p1_prefix_blocks.png")
