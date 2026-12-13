"""Drift alarm counts and alarm effectiveness plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import seaborn as sns

from .. import config
from ..common import aggregate, figures, ordering


def plot_alarm_counts(block: str, drift_alarms: pd.DataFrame, runs: pd.DataFrame | None = None):
    """Mean global alarms per run per (dataset, variant), log scale; runs = windows.csv for zero-alarm runs."""
    counts = aggregate.alarms_per_run(drift_alarms, runs)
    if counts.empty:
        return
    figures.setup_style()
    counts["dataset"] = pd.Categorical(
        counts.dataset, categories=ordering.ordered_datasets(counts), ordered=True,
    )
    counts["variant"] = pd.Categorical(
        counts.variant, categories=ordering.ordered_variants(block, counts), ordered=True,
    )
    fig, ax = plt.subplots(figsize=(11, 5.4))
    sns.barplot(data=counts, x="dataset", y="alarm_count", hue="variant", ax=ax, errorbar=None)
    positive = counts.alarm_count[counts.alarm_count > 0]
    if not positive.empty:
        ax.set_yscale("log")
        ax.set_ylim(bottom=max(float(positive.min()) * 0.6, 1e-3))
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Mean alarms per run (log scale)")
    ax.set_title(f"{block}: Mean drift alarms per run")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    figures.legend_below(ax, ncol=2, title="Variant")
    figures.save_fig(fig, f"{block.lower()}_drift_alarm_counts")


def plot_alarm_timeline(block: str, drift_alarms: pd.DataFrame):
    """Per dataset: each alarm as a stem of the accuracy change one window later."""
    df = aggregate.alarm_delta(drift_alarms)
    if df.empty:
        return
    useful = aggregate.ALARM_USEFUL_DELTA
    drift_points = config.DRIFT_POINTS_BY_BLOCK[block]
    figures.setup_style()
    for ds in ordering.per_dataset_targets(block, df):
        sub = df[df.dataset == ds]
        if sub.empty:
            continue
        seed = ordering.pick_seed(sub)
        if seed is not None:
            sub = sub[sub.seed == seed]
        variants = ordering.ordered_variants(block, sub)
        if not variants:
            continue
        gt = drift_points.get(ds)
        lim = float(np.nanmax(np.abs(sub.delta_acc.values))) if len(sub) else 0.0
        lim = max(lim, 0.01) * 1.15
        fig, axes = plt.subplots(len(variants), 1, figsize=(11, 1.05 * len(variants) + 1.0),
                                 sharex=True, sharey=True, squeeze=False)
        axes = axes[:, 0]
        for ax, v in zip(axes, variants):
            vd = sub[sub.variant == v].sort_values("instance_index")
            x = vd.instance_index.values
            d = vd.delta_acc.values
            colors = np.where(d >= useful - 1e-9, "#1a9850",
                              np.where(d <= -useful + 1e-9, "#d55e00", "0.6"))
            ax.vlines(x, 0.0, d, colors=colors, linewidth=1.8, alpha=0.95)
            ax.scatter(x, np.zeros_like(d), s=16, color="#0173b2", zorder=3,
                       edgecolor="white", linewidth=0.4)
            ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
            ax.set_ylim(-lim, lim)
            ax.set_ylabel(v, fontsize=8, rotation=0, ha="right", va="center")
            figures.add_drift_lines(ax, gt)
        figures.annotate_continuous(axes[0], gt)
        axes[-1].set_xlabel("Instance #")
        fig.suptitle(f"{block}: alarm effectiveness over time — {ds} "
                     f"(seed={seed}, stem = accuracy gained one window after the alarm; "
                     f"dot = alarm, dashed = GT drift)")
        fig.tight_layout()
        figures.save_fig(fig, f"{block.lower()}_alarm_effect_timeline_{ds}",
                         subdir=f"{block.lower()}_timelines")


def plot_alarm_effectiveness(block: str, drift_alarms: pd.DataFrame, title: str):
    """Distribution of the accuracy change after an alarm, per variant."""
    df = aggregate.alarm_delta(drift_alarms)
    if df.empty:
        return
    useful = aggregate.ALARM_USEFUL_DELTA
    figures.setup_style()
    variants = ordering.ordered_variants(block, df)
    df = df[df.variant.isin(variants)].copy()
    df["variant"] = pd.Categorical(df.variant, categories=variants, ordered=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=df, x="variant", y="delta_acc", ax=ax, showfliers=False,
                width=0.6, color="0.85", linewidth=0.9)
    sns.stripplot(data=df, x="variant", y="delta_acc", ax=ax, size=2.2,
                  alpha=0.35, color="C0", jitter=0.28)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.axhline(useful, color="#1a9850", linewidth=0.8, linestyle=":", alpha=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.22 * (hi - lo))
    label_tf = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for i, v in enumerate(variants):
        d = df[df.variant == v].delta_acc
        if d.empty:
            continue
        share = float((d >= useful - 1e-9).mean())
        ax.text(i, 0.99, f"{share:.0%}\nn={len(d)}", transform=label_tf,
                ha="center", va="top", fontsize=8, alpha=0.85)
    ax.set_xlabel("Variant")
    ax.set_ylabel(r"$\Delta$accuracy one window after alarm")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    figures.save_fig(fig, f"{block.lower()}_alarm_effectiveness")
