"""Figure style, saving and legend/annotation helpers."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config


def setup_style():
    sns.set_theme(style=config.SNS_STYLE, palette=config.PALETTE, font_scale=config.FONT_SCALE)
    plt.rcParams.update(config.PLOT_RC)


def save_fig(fig, name: str, subdir: str | None = None):
    """Save as PDF under figures/[subdir] and close the figure."""
    out_dir = config.FIGURES_DIR if subdir is None else config.FIGURES_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [fig] {path.relative_to(config.OUTPUT_DIR)}")


def add_drift_lines(ax, drift_points, color="red", alpha=0.75, ls="--"):
    if drift_points is None or drift_points == "continuous":
        return
    for x in drift_points:
        ax.axvline(x=x, color=color, alpha=alpha, linestyle=ls, linewidth=1.8, zorder=4)


def annotate_continuous(ax, drift_points):
    if drift_points == "continuous":
        ax.text(0.99, 0.02, "continuous drift", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, alpha=0.7,
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.6, edgecolor="none"))


def short_legend(ax, ncol=1, loc="best", title=None, bbox_to_anchor=None):
    leg = ax.legend(loc=loc, ncol=ncol, title=title, bbox_to_anchor=bbox_to_anchor,
                    frameon=True, framealpha=0.85)
    if leg is not None:
        leg.get_frame().set_linewidth(0.5)


def legend_below(ax, ncol=2, title=None, y=None, pad_pts=10.0):
    """Legend under the axes, below the x tick labels and axis label."""
    if y is None:
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_bb = ax.get_window_extent(renderer)
        bottom = ax_bb.y0
        items = [t for t in ax.get_xticklabels() if t.get_text()]
        if ax.xaxis.label.get_text():
            items.append(ax.xaxis.label)
        for item in items:
            try:
                bottom = min(bottom, item.get_window_extent(renderer).y0)
            except Exception:
                continue
        if ax_bb.height > 0:
            y = (bottom - ax_bb.y0 - pad_pts) / ax_bb.height
        else:
            y = -0.24
    return short_legend(ax, ncol=ncol, loc="upper center", title=title,
                        bbox_to_anchor=(0.5, y))


def figure_legend(fig, axes, ncol=2, title=None, y=0.93):
    """One figure-level legend merging (and removing) the axes legends."""
    axes = list(axes if isinstance(axes, (list, tuple)) else axes.ravel())
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label and label not in labels:
                handles.append(handle)
                labels.append(label)
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
    if not handles:
        return None
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y),
                     ncol=ncol, title=title, frameon=True, framealpha=0.9)
    leg.get_frame().set_linewidth(0.5)
    return leg


def arff_attribute_names(dataset: str) -> list[str] | None:
    """Feature names of a real dataset, read from its ARFF header."""
    path = config.ARFF_FILES.get(dataset)
    if path is None or not path.exists():
        return None
    names = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped.upper().startswith("@ATTRIBUTE"):
                names.append(stripped.split()[1].strip("'\""))
            elif stripped.upper().startswith("@DATA"):
                break
    return names[:-1] if len(names) > 1 else None
