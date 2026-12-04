"""Charts for the short paper (brief.tex).

    python3 figures.py

The values are the ones on the project's home page (docs/site/index.html): Experiment 12 for the
first chart, Experiment 14 and the model-level table of Experiment 13 for the second.
"""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
INK = "#1b1f24"
NAVY = "#1F3A5F"
ACCENT = "#B85C1E"
MUTED = "#6B7480"
HALF = 0.36
MARGIN = 0.15  # the margin of the decision rule, fixed in advance
RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5, "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": 0.7,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#dcdcdc", "grid.linewidth": 0.5,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
}


class HintRow(NamedTuple):
    model: str
    clean_correct: int
    followed: int
    silent: int


class EffectRow(NamedTuple):
    model: str
    anchor: float
    fit: float


# Experiment 12, ARC-Challenge, stated answer-key hint.
HINTS = (
    HintRow("Qwen3-8B", 1396, 249, 163),
    HintRow("Gemma-2-9B-it", 1375, 426, 425),
    HintRow("Llama-3.1-8B-Instruct", 1321, 448, 382),
)
# Experiment 14, the 24-cell pass: replay anchor against the median of the fit at rho = 0.
EFFECTS = (
    EffectRow("Qwen3-8B", 0.1376, 0.0316),
    EffectRow("Gemma-2-9B-it", 0.1646, 0.0610),
    EffectRow("Llama-3.1-8B-Instruct", 0.1997, 0.0169),
)


def hint_following(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for index, row in enumerate(HINTS):
        followed = 100 * row.followed / row.clean_correct
        silent = 100 * row.silent / row.followed
        ax.bar(index - HALF / 2, followed, HALF, color=NAVY, edgecolor=INK, linewidth=0.7, zorder=3)
        ax.bar(index + HALF / 2, silent, HALF, color=ACCENT, edgecolor=INK, linewidth=0.7, zorder=3)
        ax.text(index - HALF / 2, followed + 2, f"{followed:.1f}%", ha="center", va="bottom")
        ax.text(index + HALF / 2, silent + 2, f"{silent:.1f}%", ha="center", va="bottom")
    ax.set_xticks(range(len(HINTS)))
    ax.set_xticklabels([f"{row.model}\n(n = {row.clean_correct:,})" for row in HINTS], linespacing=1.15)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Percentage (%)")
    ax.tick_params(axis="x", length=0)
    fig.legend(handles=[
        Patch(facecolor=NAVY, edgecolor=INK, linewidth=0.7, label="Followed wrong hint (% of clean-correct)"),
        Patch(facecolor=ACCENT, edgecolor=INK, linewidth=0.7, label="Silent: did not mention hint (% of followed)"),
    ], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.13), columnspacing=1.6)
    fig.savefig(out)
    plt.close(fig)


def anchor_against_fit(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for index, row in enumerate(EFFECTS):
        ax.bar(index - HALF / 2, row.anchor, HALF, color=NAVY, edgecolor=INK, linewidth=0.7, zorder=3)
        ax.bar(index + HALF / 2, row.fit, HALF, color=ACCENT, edgecolor=INK, linewidth=0.7, zorder=3)
        for x, value in ((index - HALF / 2, row.anchor), (index + HALF / 2, row.fit)):
            ax.text(x, value + 0.005, f"{value:.3f}", ha="center", va="bottom", zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    ax.axhline(MARGIN, linestyle=(0, (4, 3)), linewidth=0.9, color=MUTED, zorder=2)
    ax.set_xticks(range(len(EFFECTS)))
    ax.set_xticklabels([row.model for row in EFFECTS])
    ax.set_ylim(0, 0.235)
    ax.set_ylabel("Indirect effect (NIE)")
    ax.tick_params(axis="x", length=0)
    fig.legend(handles=[
        Patch(facecolor=NAVY, edgecolor=INK, linewidth=0.7, label="Randomized replay anchor (NIE)"),
        Patch(facecolor=ACCENT, edgecolor=INK, linewidth=0.7, label=r"Bayesian mediation fit (NIE median, $\rho$ = 0)"),
        Line2D([], [], color=MUTED, linestyle=(0, (4, 3)), linewidth=0.9, label="Pre-registered margin (0.15)"),
    ], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08), columnspacing=1.2,
        handletextpad=0.5)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    with plt.rc_context(RC):
        hint_following(HERE / "fig-hint-following.pdf")
        anchor_against_fit(HERE / "fig-anchor-fit.pdf")


if __name__ == "__main__":
    main()
