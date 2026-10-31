"""Feature importance plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config
from ..common import aggregate, figures, ordering


def plot_importance_heatmap(block: str, feat_imp: pd.DataFrame):
    """Mean importance x d per (dataset, feature); noise features outlined."""
    if feat_imp is None or len(feat_imp) == 0:
        return
    figures.setup_style()
    datasets = ordering.ordered_datasets(feat_imp)
    if not datasets:
        return
    rows, noise_spans = {}, {}
    for ds in datasets:
        sub = feat_imp[feat_imp.dataset == ds]
        if sub.empty:
            continue
        width = int(sub.feature_index.max()) + 1
        mean_imp = sub.groupby("feature_index").importance.mean()
        # importance * d: 1.0 = exactly a uniform share.
        rows[ds] = mean_imp.reindex(range(width)) * width
        idx = aggregate.noise_feature_indices(ds, width)
        if idx:
            noise_spans[ds] = (min(idx), max(idx))
    if not rows:
        return
    pv = pd.DataFrame(rows).T.reindex([d for d in datasets if d in rows])

    n_col = pv.shape[1]
    fig, ax = plt.subplots(figsize=(min(16, 0.42 * n_col + 4.5), 0.5 * len(pv.index) + 2.4))
    vmax = max(float(np.nanquantile(pv.values, 0.98)), 1.2)
    norm = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=vmax)
    sns.heatmap(pv, cmap="vlag", norm=norm, ax=ax,
                annot=n_col <= 20, fmt=".1f",
                linewidths=0.4, linecolor="white",
                cbar_kws={"label": "importance relative to uniform (1.0 = 1/d)",
                          "extend": "max"})
    for y, ds in enumerate(pv.index):
        span = noise_spans.get(ds)
        if span is None:
            continue
        lo, hi = span
        ax.add_patch(plt.Rectangle((lo, y), hi - lo + 1, 1, fill=False,
                                   edgecolor="black", linewidth=1.6, zorder=5))
    ax.set_title(f"{block}: feature importance per dataset (1.0 = a uniform share of the total)")
    ax.set_xlabel("Feature index (within that dataset)")
    ax.set_ylabel("Dataset")
    ax.text(0.995, -0.14, "black outline = injected noise features",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, alpha=0.8)
    fig.tight_layout()
    figures.save_fig(fig, f"{block.lower()}_feature_importance_heatmap")


def plot_importance_evolution(block: str, feat_imp: pd.DataFrame, datasets: list[str]):
    """Top-5 feature importances over time for the last DA variant (first seed)."""
    if feat_imp is None or len(feat_imp) == 0:
        return
    figures.setup_style()
    present = [ds for ds in datasets if ds in feat_imp.dataset.unique()]
    da_variants = [v for v in ordering.ordered_variants(block, feat_imp) if v.startswith("DA-")]
    if not da_variants:
        return
    chosen_v = da_variants[-1]
    has_drift_flag = "is_drifting" in feat_imp.columns
    drift_points = config.DRIFT_POINTS_BY_BLOCK[block]
    for ds in present:
        sub = feat_imp[(feat_imp.dataset == ds) & (feat_imp.variant == chosen_v)]
        if sub.empty:
            continue
        seed_to_use = sorted(sub.seed.unique())[0]
        sub = sub[sub.seed == seed_to_use]
        top_feats = (sub.groupby("feature_index").importance.mean()
                     .sort_values(ascending=False).head(5).index.tolist())
        sub = sub[sub.feature_index.isin(top_feats)]
        feature_names = figures.arff_attribute_names(ds)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        drift_marked = False
        for i, f in enumerate(top_feats):
            fs = sub[sub.feature_index == f].sort_values("instance_index")
            if feature_names is not None and f < len(feature_names):
                label = feature_names[f]
            else:
                label = f"feat {f}"
            ax.plot(fs.instance_index, fs.importance, label=label,
                    linewidth=1.0, color=f"C{i}")
            if has_drift_flag:
                dr = fs[pd.to_numeric(fs.is_drifting, errors="coerce").fillna(0) > 0]
                if not dr.empty:
                    ax.scatter(dr.instance_index, dr.importance, marker="x",
                               s=28, color=f"C{i}", linewidths=1.1, zorder=5,
                               label="drift-flagged" if not drift_marked else None)
                    drift_marked = True
        drift_pts = drift_points.get(ds)
        figures.add_drift_lines(ax, drift_pts)
        figures.annotate_continuous(ax, drift_pts)
        ax.set_xlabel("Instance #")
        ax.set_ylabel("Importance")
        note = " (× = feature flagged drifting)" if drift_marked else ""
        ax.set_title(f"{block} ({chosen_v}, seed={seed_to_use}): top-5 feature importance — {ds}{note}")
        figures.short_legend(ax, ncol=6)
        fig.tight_layout()
        figures.save_fig(fig, f"{block.lower()}_importance_evolution_{ds}",
                         subdir=f"{block.lower()}_extra")
