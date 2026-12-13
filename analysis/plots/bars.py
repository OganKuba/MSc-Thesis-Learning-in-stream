"""Grouped bar charts and per-variant scatter plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config
from ..common import aggregate, figures, ordering

# Recovery depth metrics: (column in recovery_table, axis label).
RECOVERY_METRICS = [
    ("mean_max_drop", "Mean max accuracy drop after drift"),
    ("mean_area", "Mean area under recovery curve"),
]


def plot_kappa_heatmap(block: str, summary: pd.DataFrame, fname: str, figsize, rotation: int,
                       upright_y: bool = False):
    """Annotated kappa heatmap, variants x datasets."""
    pv = ordering.metric_pivot(block, summary, "kappa_mean", index="variant", columns="dataset")
    if pv.empty:
        return
    figures.setup_style()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(pv, annot=True, fmt=".3f", cmap="viridis", ax=ax, cbar_kws={"label": r"$\kappa$"})
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Variant")
    ax.set_title(f"{block}: kappa heatmap (variants × datasets)")
    plt.setp(ax.get_xticklabels(), rotation=rotation, ha="right")
    if upright_y:
        plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    figures.save_fig(fig, fname)


def plot_metric_bar(block: str, summary: pd.DataFrame, metric_col: str,
                    fname: str, ylabel: str, title: str):
    """Bars per (dataset, variant) with +/- 1 SD over seeds."""
    if summary is None or metric_col not in summary.columns:
        return
    figures.setup_style()
    df = ordering.drop_saturated(block, summary, metric_col).copy()
    datasets = ordering.ordered_datasets(df)
    variants = ordering.ordered_variants(block, df)
    df["dataset"] = pd.Categorical(df.dataset, categories=datasets, ordered=True)
    df["variant"] = pd.Categorical(df.variant, categories=variants, ordered=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=df, x="dataset", y=metric_col, hue="variant", ax=ax, errorbar=None)
    _add_sd_whiskers(ax, df, metric_col, datasets, variants)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    figures.legend_below(ax, ncol=2, title="Variant")
    figures.save_fig(fig, fname)


def _add_sd_whiskers(ax, df: pd.DataFrame, metric_col: str, datasets, variants):
    """Draw +/- 1 SD whiskers from the matching *_std column."""
    std_col = metric_col.replace("_mean", "_std")
    if not metric_col.endswith("_mean") or std_col not in df.columns:
        return
    std_pv = df.pivot_table(index="variant", columns="dataset", values=std_col, observed=False)
    for patch, variant, dataset in bar_cells(ax, datasets, variants):
        if variant not in std_pv.index or dataset not in std_pv.columns:
            continue
        sd = std_pv.loc[variant, dataset]
        height = patch.get_height()
        if not np.isfinite(sd) or sd <= 0 or not np.isfinite(height):
            continue
        ax.errorbar(patch.get_x() + patch.get_width() / 2.0, height, yerr=sd,
                    fmt="none", ecolor="black", elinewidth=0.7, capsize=1.6,
                    capthick=0.7, alpha=0.65, zorder=5)


def bar_cells(ax, datasets, variants):
    """(patch, variant, dataset) of a dodged seaborn barplot, matched by the bar's x-centre.

    One container per hue level (in variant order); a bar of hue k over category i is centred at
    i + (k + 0.5 - n/2) * width, so a cell seaborn skipped does not shift the later bars.
    """
    n = len(variants)
    for k, (container, variant) in enumerate(zip(ax.containers, variants)):
        for patch in container.patches:
            centre = patch.get_x() + patch.get_width() / 2.0
            i = int(round(centre - (k + 0.5 - n / 2.0) * patch.get_width()))
            if 0 <= i < len(datasets):
                yield patch, variant, datasets[i]


def plot_recovery(block: str, recovery: pd.DataFrame):
    """Recovery depth per (dataset, variant): max accuracy drop and area."""
    agg = aggregate.recovery_table(recovery)
    if agg.empty:
        return
    metrics = [(col, lab) for col, lab in RECOVERY_METRICS if col in agg.columns]
    if not metrics:
        return
    figures.setup_style()
    agg["dataset"] = pd.Categorical(agg.dataset, categories=ordering.ordered_datasets(agg), ordered=True)
    agg["variant"] = pd.Categorical(agg.variant, categories=ordering.ordered_variants(block, agg),
                                    ordered=True)
    fig, axes = plt.subplots(1, len(metrics), figsize=(7 * len(metrics), 5.4), squeeze=False)
    axes = axes[0]
    for ax, (col, label) in zip(axes, metrics):
        sns.barplot(data=agg, x="dataset", y=col, hue="variant", ax=ax, errorbar=None)
        ax.set_xlabel("Dataset")
        ax.set_ylabel(label)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        if ax.get_legend() is not None:
            ax.get_legend().remove()
    figures.figure_legend(fig, axes, ncol=5, title="Variant", y=0.99)
    fig.suptitle(f"{block}: Recovery depth per (dataset, variant)", y=0.86)
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    figures.save_fig(fig, f"{block.lower()}_recovery_depth")


def plot_feature_selection_overview(block: str, feat_sel: pd.DataFrame, summary: pd.DataFrame):
    """Mean selected feature count (over rows) and stability ratio per (dataset, variant)."""
    fname = f"{block.lower()}_feature_selection_overview"
    if aggregate.is_static_selection(feat_sel):
        print(f"  [skip] {fname}: static selection (no non-initial triggers)")
        return
    agg = aggregate.feature_selection_summary(feat_sel)
    if agg.empty:
        return
    agg = agg.merge(summary[["dataset", "variant", "mean_selected_feature_count"]],
                    on=["dataset", "variant"], how="left")
    figures.setup_style()
    agg["dataset"] = pd.Categorical(agg.dataset, categories=ordering.ordered_datasets(agg), ordered=True)
    agg["variant"] = pd.Categorical(agg.variant, categories=ordering.ordered_variants(block, agg),
                                    ordered=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=agg, x="dataset", y="mean_selected_feature_count", hue="variant",
                ax=axes[0], errorbar=None)
    axes[0].set_title("Mean selected feature count")
    axes[0].set_ylabel("# features")
    plt.setp(axes[0].get_xticklabels(), rotation=25, ha="right")
    figures.short_legend(axes[0], ncol=2, title="Variant")

    sns.barplot(data=agg, x="dataset", y="mean_stability", hue="variant",
                ax=axes[1], errorbar=None)
    axes[1].set_title("Mean stability ratio")
    axes[1].set_ylabel("stability")
    plt.setp(axes[1].get_xticklabels(), rotation=25, ha="right")
    if axes[1].get_legend() is not None:
        axes[1].get_legend().remove()

    fig.suptitle(f"{block}: feature selection summary")
    fig.tight_layout()
    figures.save_fig(fig, fname)


def scatter_rows(summary: pd.DataFrame, x_col: str) -> pd.DataFrame:
    """Rows with finite kappa and x_col, cut to the datasets all variants share (if any)."""
    rows = summary.assign(kappa_mean=pd.to_numeric(summary.kappa_mean, errors="coerce"),
                          **{x_col: pd.to_numeric(summary[x_col], errors="coerce")})
    rows = rows.dropna(subset=["kappa_mean", x_col])
    shared = set.intersection(*(set(g.dataset) for _, g in rows.groupby("variant"))) if len(rows) else set()
    return rows[rows.dataset.isin(shared)] if shared else rows


def plot_variant_scatter(summary: pd.DataFrame, x_col: str, xlabel: str,
                         title: str, fname: str):
    """Mean kappa against another per-variant mean, one labelled point per variant.

    Both means run over the same datasets: those where x_col and kappa are finite for every
    variant (or, if no dataset qualifies for all, the finite rows of each variant).
    """
    figures.setup_style()
    summary = scatter_rows(summary, x_col)
    if summary.empty:
        return
    agg = summary.groupby("variant").agg(
        kappa=("kappa_mean", "mean"),
        x=(x_col, "mean"),
    ).reset_index()
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette(config.PALETTE, n_colors=len(agg))
    for color, (_, r) in zip(palette, agg.iterrows()):
        ax.scatter(r.x, r.kappa, color=color, s=140, edgecolor="black", linewidth=0.5)
        ax.annotate(r.variant, (r.x, r.kappa), fontsize=8,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"Mean $\kappa$")
    ax.set_title(title)
    fig.tight_layout()
    figures.save_fig(fig, fname)
