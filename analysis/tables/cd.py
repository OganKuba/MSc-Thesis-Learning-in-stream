"""Nemenyi critical-difference diagrams inside each model family (Demsar, 2006).

Uses the same per-dataset means and Friedman test as tables.hypothesis.friedman_family, so a
diagram shows the comparison of the Friedman table next to it. The Nemenyi post-hoc (the bars
joining methods whose average ranks differ by less than CD) is drawn only when Friedman rejects.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import studentized_range

from .. import config
from ..common import figures
from . import hypothesis

ALPHA = 0.05


def critical_difference(k: int, n: int, alpha: float = ALPHA) -> float:
    """Nemenyi CD = q_alpha * sqrt(k (k + 1) / (6 N)), q_alpha = studentized range / sqrt(2)."""
    q = studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def _cliques(ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    """Maximal runs [i, j] of rank-sorted methods whose rank span is below CD."""
    out = []
    for i in range(len(ranks)):
        j = i
        while j + 1 < len(ranks) and ranks[j + 1] - ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in out):
            out.append((i, j))
    return out


def plot_cd(names: list[str], ranks: np.ndarray, cd: float | None, title: str, name: str):
    """Classic CD diagram: rank axis on top, best methods on the left; cd None = no post-hoc."""
    order = np.argsort(ranks)
    names = [names[i] for i in order]
    ranks = np.asarray(ranks)[order]
    k = len(names)
    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(7.0, 1.2 + 0.28 * half + 0.2 * k / 2))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.6, hi + 0.6)
    top = 0.0
    ax.hlines(top, lo, hi, color="black", lw=1)
    for r in range(lo, hi + 1):
        ax.vlines(r, top, top + 0.08, color="black", lw=1)
        ax.text(r, top + 0.12, str(r), ha="center", va="bottom", fontsize=8)
    step = 0.25
    for idx, (nm, rk) in enumerate(zip(names, ranks)):
        left = idx < half
        row = idx if left else k - 1 - idx
        y = -0.35 - step * row
        x_text = lo - 0.5 if left else hi + 0.5
        ax.plot([rk, rk, x_text], [top, y, y], color="black", lw=0.8)
        ax.text(x_text + (-0.05 if left else 0.05), y, f"{nm} ({rk:.2f})",
                ha="right" if left else "left", va="center", fontsize=8)
    if cd is not None:
        ax.plot([lo, lo + cd], [top + 0.45, top + 0.45], color="black", lw=1.5)
        ax.text(lo + cd / 2, top + 0.5, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
        for c, (i, j) in enumerate(_cliques(ranks, cd)):
            y = -0.15 - 0.07 * c
            ax.plot([ranks[i] - 0.03, ranks[j] + 0.03], [y, y], color="black", lw=3)
    ax.set_ylim(-0.45 - step * half, top + 0.8)
    ax.axis("off")
    ax.set_title(title, fontsize=9)
    figures.save_fig(fig, name)


def write_cd_diagrams(block: str, per_run, families: dict[str, list[str]],
                      metrics=tuple(config.CD_DIAGRAM_METRICS)):
    """One diagram per (family, metric) with at least two complete datasets."""
    for metric in metrics:
        for fam, variants in families.items():
            res = hypothesis.friedman_family(per_run, variants, metric)
            if res is None:
                continue
            ranks = res["avg_ranks"]
            sig = res["p"] < ALPHA
            cd = critical_difference(res["k"], res["N"]) if sig else None
            p_txt = "p < 0.001" if res["p"] < 0.001 else f"p = {res['p']:.3f}"
            title = (f"{block} {fam}: {metric}, Friedman {p_txt}, N = {res['N']}"
                     + ("" if sig else " (n.s., no post-hoc)"))
            plot_cd(list(ranks.index), ranks.values, cd, title,
                    f"{block.lower()}_cd_{fam.lower()}_{metric}")
