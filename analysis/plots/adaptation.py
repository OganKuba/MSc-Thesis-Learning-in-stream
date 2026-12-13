"""DA-SRP / DA-ARF adaptation action plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import seaborn as sns

from .. import config
from ..common import aggregate, figures, ordering

# Per-learner action letters written by RunDetailedRecorder.
LEARNER_ACTION_LABEL = {"K": "KEEP", "S": "SURGICAL", "F": "FULL", "N": "NO_REPL"}
LEARNER_ACTION_COLOR = {"K": "0.78", "S": "#0173B2", "F": "#D55E00", "N": "#CC78BC"}


def plot_adaptation_stacked(block: str, events: pd.DataFrame):
    """Share of each adaptation action per dataset, one panel per variant."""
    agg = aggregate.adaptation_summary(events)
    if agg.empty:
        return
    figures.setup_style()
    cats = [c for c in aggregate.ACTION_COLS if c in agg.columns]
    variants = ordering.ordered_variants(block, agg)
    datasets = ordering.ordered_datasets(agg)
    fig, axes = plt.subplots(1, max(len(variants), 1),
                             figsize=(4.5 * max(len(variants), 1), 4.5),
                             sharey=True, squeeze=False)
    axes = axes[0]
    palette = sns.color_palette(config.PALETTE, n_colors=len(cats))
    for ax, v in zip(axes, variants):
        vd_all = agg[agg.variant == v].set_index("dataset").reindex(datasets)
        n_events = vd_all["n_events"].fillna(0) if "n_events" in vd_all.columns else None
        vd = vd_all[cats].fillna(0)
        totals = vd.sum(axis=1).replace(0, np.nan)
        prop = vd.div(totals, axis=0).fillna(0)
        bottom = np.zeros(len(prop))
        for color, c in zip(palette, cats):
            ax.bar(prop.index.astype(str), prop[c].values, bottom=bottom,
                   label=aggregate.ACTION_LABEL[c], color=color)
            bottom += prop[c].values
        if n_events is not None:
            tf = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            for xi, ds in enumerate(datasets):
                n = int(n_events.get(ds, 0))
                if n == 0:
                    ax.text(xi, 0.5, "no\nevents", ha="center", va="center", fontsize=7,
                            color="0.35", style="italic", transform=tf)
                ax.text(xi, 1.015, f"n={n}", ha="center", va="bottom", fontsize=6.5,
                        color="0.35", transform=tf)
        ax.set_ylim(0, 1.0)
        ax.set_title(v, pad=18)
        ax.set_ylabel("Proportion")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    figures.figure_legend(fig, axes, ncol=min(6, len(cats)), y=0.91)
    fig.suptitle(f"{block}: adaptation action proportions per variant", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    figures.save_fig(fig, f"{block.lower()}_adaptation_actions")


def plot_adaptation_timeline(block: str, events: pd.DataFrame):
    """Per dataset: adaptation actions on the instance axis (first seed)."""
    if events is None or len(events) == 0:
        return
    figures.setup_style()
    cats_all = [c for c in aggregate.ACTION_COLS if c in events.columns]
    if not cats_all:
        return
    drift_points = config.DRIFT_POINTS_BY_BLOCK[block]
    for ds in ordering.per_dataset_targets(block, events):
        sub = events[events.dataset == ds]
        if sub.empty:
            continue
        seed = ordering.pick_seed(sub)
        if seed is not None:
            sub = sub[sub.seed == seed]
        variants = ordering.ordered_variants(block, sub)
        if not variants:
            continue
        gt = drift_points.get(ds)
        fig, axes = plt.subplots(len(variants), 1,
                                 figsize=(11, 1.7 * len(variants) + 1.0),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        for ax, v in zip(axes, variants):
            vd = sub[sub.variant == v]
            cats = [c for c in cats_all if pd.to_numeric(vd[c], errors="coerce").fillna(0).abs().sum() > 0]
            for lane, c in enumerate(cats):
                vals = pd.to_numeric(vd[c], errors="coerce").fillna(0)
                mask = vals > 0
                if mask.any():
                    ax.scatter(vd.instance_index[mask], [lane] * int(mask.sum()),
                               s=12 + 6 * vals[mask].clip(upper=10), alpha=0.7,
                               color=f"C{lane}", edgecolor="none")
            ax.set_yticks(range(len(cats)))
            ax.set_yticklabels([aggregate.ACTION_LABEL[c] for c in cats], fontsize=8)
            ax.set_ylim(-0.5, max(len(cats) - 0.5, 0.5))
            ax.set_ylabel(v, fontsize=9)
            figures.add_drift_lines(ax, gt)
        figures.annotate_continuous(axes[0], gt)
        axes[-1].set_xlabel("Instance #")
        fig.suptitle(f"{block}: adaptation actions over time — {ds} "
                     f"(seed={seed}, dashed=GT drift)")
        fig.tight_layout()
        figures.save_fig(fig, f"{block.lower()}_adaptation_timeline_{ds}",
                         subdir=f"{block.lower()}_timelines")


def plot_learner_lanes(block: str, events: pd.DataFrame, max_variants: int = 3):
    """Per-learner raster: action taken and drifting features in its subspace."""
    long = aggregate.explode_per_learner(events)
    if long.empty:
        return
    drift_points = config.DRIFT_POINTS_BY_BLOCK[block]
    figures.setup_style()
    for ds in ordering.per_dataset_targets(block, long):
        sub = long[long.dataset == ds]
        if sub.empty:
            continue
        seed = ordering.pick_seed(sub)
        if seed is not None:
            sub = sub[sub.seed == seed]
        variants = ordering.ordered_variants(block, sub)[:max_variants]
        if not variants:
            continue
        gt = drift_points.get(ds)
        fig, axes = plt.subplots(len(variants), 2, sharex=True,
                                 figsize=(12.5, 2.2 * len(variants) + 1.2), squeeze=False)
        n_learners = int(sub.learner.max()) + 1
        overlap_max = float(np.nanmax(sub.overlap.values)) if sub.overlap.notna().any() else 0.0
        scatter_for_bar = None
        for row_i, v in enumerate(variants):
            vd = sub[sub.variant == v]
            ax_a, ax_o = axes[row_i, 0], axes[row_i, 1]
            for letter, group in vd.groupby("action"):
                ax_a.scatter(group.instance_index, group.learner, s=10,
                             color=LEARNER_ACTION_COLOR.get(letter, "C4"),
                             label=LEARNER_ACTION_LABEL.get(letter, letter),
                             edgecolor="none", alpha=0.85)
            scatter_for_bar = ax_o.scatter(vd.instance_index, vd.learner, s=10, c=vd.overlap,
                                           cmap="viridis", vmin=0, vmax=max(overlap_max, 1),
                                           edgecolor="none", alpha=0.9)
            for ax in (ax_a, ax_o):
                ax.set_ylim(-0.6, n_learners - 0.4)
                ax.set_yticks(range(n_learners))
                ax.set_yticklabels(range(n_learners), fontsize=6)
                figures.add_drift_lines(ax, gt)
            ax_a.set_ylabel(f"{v}\nlearner", fontsize=8)
            if row_i == 0:
                ax_a.set_title("action taken", fontsize=10)
                ax_o.set_title("drifting features in learner's subspace", fontsize=10)
        for ax in axes[-1, :]:
            ax.set_xlabel("Instance #")
        figures.annotate_continuous(axes[0, 0], gt)
        figures.figure_legend(fig, axes[:, 0], ncol=4, title=None, y=0.965)
        if scatter_for_bar is not None:
            fig.colorbar(scatter_for_bar, ax=axes[:, 1].tolist(), label="overlap",
                         fraction=0.03, pad=0.02)
        fig.suptitle(f"{block}: per-learner adaptation — {ds} (seed={seed})", y=0.995)
        figures.save_fig(fig, f"{block.lower()}_learner_lanes_{ds}",
                         subdir=f"{block.lower()}_timelines")


def plot_action_vs_overlap(block: str, events: pd.DataFrame, title: str):
    """Share of each action by the number of drifting features in the subspace."""
    long = aggregate.explode_per_learner(events)
    if long.empty or long.overlap.isna().all():
        return
    figures.setup_style()
    long = long.copy()
    long["overlap_bucket"] = np.where(long.overlap >= 3, "3+", long.overlap.astype("Int64").astype(str))
    order = [b for b in ["0", "1", "2", "3+"] if b in set(long.overlap_bucket)]
    variants = ordering.ordered_variants(block, long)
    fig, axes = plt.subplots(1, len(variants), figsize=(3.4 * len(variants) + 1.2, 5.0),
                             sharey=True, squeeze=False)
    axes = axes[0]
    letters = [l for l in ["K", "S", "F", "N"] if l in set(long.action)]
    for ax, v in zip(axes, variants):
        vd = long[long.variant == v]
        bottom = np.zeros(len(order))
        totals = np.array([max((vd.overlap_bucket == b).sum(), 1) for b in order], dtype=float)
        for letter in letters:
            vals = np.array([((vd.overlap_bucket == b) & (vd.action == letter)).sum()
                             for b in order], dtype=float) / totals
            ax.bar(order, vals, bottom=bottom, width=0.72,
                   color=LEARNER_ACTION_COLOR.get(letter, "C4"),
                   label=LEARNER_ACTION_LABEL.get(letter, letter))
            bottom += vals
        ax.set_title(v, fontsize=10)
        ax.set_xlabel("drifting features\nin subspace")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("share of (event, learner) pairs")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle(title, y=0.985)
    figures.figure_legend(fig, axes, ncol=4, y=0.93)
    figures.save_fig(fig, f"{block.lower()}_action_vs_overlap")
