"""Plots over the instance axis: windowed kappa, selections, causality."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt

from .. import config, loaders
from ..common import aggregate, figures, ordering


def plot_kappa_timeseries(block: str, windows: pd.DataFrame, top_n: int | None = None,
                          variants_only: list[str] | None = None):
    """Per dataset: windowed kappa per variant, averaged across seeds (optionally only some variants)."""
    if windows is None or "kappa" not in windows.columns:
        return
    drift_points = config.DRIFT_POINTS_BY_BLOCK[block]
    prefix = block.lower()
    windows = aggregate.full_windows(windows)
    figures.setup_style()
    for ds in ordering.per_dataset_targets(block, windows):
        sub = windows[windows.dataset == ds]
        if len(sub) == 0:
            continue
        variants = ordering.ordered_variants(block, sub)
        if variants_only is not None:
            variants = [v for v in variants if v in variants_only]
        if top_n is not None and len(variants) > top_n:
            best = sub.groupby("variant")["kappa"].mean().sort_values(ascending=False).head(top_n).index
            variants = [v for v in variants if v in best]
        fig, ax = plt.subplots(figsize=(11, 4.5))
        linestyles = ["-", "--", "-.", ":"]
        for i, v in enumerate(variants):
            vd = sub[sub.variant == v]
            agg = vd.groupby("end_instance", as_index=False)["kappa"].mean().sort_values("end_instance")
            if agg.empty:
                continue
            ax.plot(agg.end_instance, agg["kappa"], label=v, linewidth=1.2,
                    linestyle=linestyles[i % len(linestyles)])
        drift_pts = drift_points.get(ds)
        figures.add_drift_lines(ax, drift_pts)
        figures.annotate_continuous(ax, drift_pts)
        ax.set_xlabel("Instance #")
        ax.set_ylabel(r"$\kappa$ (window)")
        ax.set_title(f"{block}: kappa over time — {ds}")
        figures.short_legend(ax, ncol=2, title="Variant")
        fig.tight_layout()
        figures.save_fig(fig, f"{prefix}_kappa_timeseries_{ds}", subdir=f"{prefix}_timeseries")


def n_features(dataset: str, feat_imp: pd.DataFrame | None, feat_sel: pd.DataFrame) -> int:
    """Number of features of a dataset: max feature_index + 1 in feature_importance.csv,
    else the largest selected index + 1."""
    if feat_imp is not None and len(feat_imp) and "feature_index" in feat_imp.columns:
        fi = feat_imp[feat_imp.dataset == dataset]
        if len(fi):
            return int(fi.feature_index.max()) + 1
    top = [max(loaders.parse_pipe_int(s), default=-1) for s in feat_sel.selected_features]
    return max(top, default=-1) + 1


def plot_selection_timeline(block: str, feat_sel: pd.DataFrame, variant_filter=None,
                            feat_imp: pd.DataFrame | None = None):
    """Indices of the selected features over time (first seed, all variants passing the filter);
    feat_imp (feature_importance.csv) gives the true feature count for the noise band."""
    if feat_sel is None or len(feat_sel) == 0:
        return
    drift_points = config.DRIFT_POINTS_BY_BLOCK[block]
    figures.setup_style()
    for ds in ordering.per_dataset_targets(block, feat_sel):
        sub = feat_sel[feat_sel.dataset == ds]
        variants = ordering.ordered_variants(block, sub)
        if variant_filter is not None:
            variants = [v for v in variants if variant_filter(v)]
        if not variants:
            continue
        seed = ordering.pick_seed(sub)
        gt = drift_points.get(ds)
        fig, axes = plt.subplots(len(variants), 1, figsize=(11, 1.7 * len(variants) + 1.0),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        for v, ax in zip(variants, axes):
            vd = sub[sub.variant == v]
            if seed is not None:
                vd = vd[vd.seed == seed]
            vd = vd.sort_values("instance_index")
            for _, r in vd.iterrows():
                feats = loaders.parse_pipe_int(r.selected_features)
                if feats:
                    ax.plot([r.instance_index] * len(feats), feats, "s",
                            color="C0", markersize=2.5)
            figures.add_drift_lines(ax, gt)
            ax.set_ylabel(f"{v}\nfeat idx", fontsize=8)
        # Shade the injected-noise feature band on every lane.
        total = n_features(ds, feat_imp, sub)
        noise_idx = aggregate.noise_feature_indices(ds, total)
        for ax in axes:
            ax.set_ylim(-0.5, max(total - 0.5, 1))
            if noise_idx:
                ax.axhspan(min(noise_idx) - 0.5, max(noise_idx) + 0.5,
                           color="red", alpha=0.08, zorder=0)
        figures.annotate_continuous(axes[0], gt)
        axes[-1].set_xlabel("Instance #")
        note = " (red band = injected noise)" if noise_idx else ""
        fig.suptitle(f"{block}: selection timeline (seed={seed}) — {ds}{note}")
        fig.tight_layout()
        figures.save_fig(fig, f"{block.lower()}_selection_timeline_{ds}",
                         subdir=f"{block.lower()}_timelines")


def plot_causality_overlay(block: str, windows: pd.DataFrame, drift_alarms: pd.DataFrame,
                           events: pd.DataFrame, dataset: str, variant: str):
    """Windowed kappa with alarms (top) and adaptation actions (bottom)."""
    if windows is None or windows.empty:
        return
    wsub = aggregate.full_windows(windows[(windows.dataset == dataset) & (windows.variant == variant)])
    if wsub.empty or "kappa" not in wsub.columns:
        return
    figures.setup_style()
    gt = config.DRIFT_POINTS_BY_BLOCK[block].get(dataset)
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.4]})
    ax0, ax1 = axes

    kagg = wsub.groupby("end_instance", as_index=False).kappa.mean().sort_values("end_instance")
    ax0.plot(kagg.end_instance, kagg.kappa, color="C0", linewidth=1.4, label=r"$\kappa$ (window)")
    figures.add_drift_lines(ax0, gt)
    if drift_alarms is not None and not drift_alarms.empty:
        galarms = aggregate.global_alarms(drift_alarms)
        asub = galarms[(galarms.dataset == dataset) & (galarms.variant == variant)]
        seed = ordering.pick_seed(asub)
        if seed is not None:
            asub = asub[asub.seed == seed]
        for i, x in enumerate(asub.instance_index.values):
            ax0.axvline(x, color="C3", alpha=0.35, linewidth=0.7,
                        label="detector alarm" if i == 0 else None)
    ax0.set_ylabel(r"$\kappa$")
    ax0.set_title(f"{block}: alarm → adaptation → recovery — {dataset} ({variant})")
    figures.short_legend(ax0, ncol=2)

    if events is not None and not events.empty:
        esub = events[(events.dataset == dataset) & (events.variant == variant)]
        seed = ordering.pick_seed(esub)
        if seed is not None:
            esub = esub[esub.seed == seed]
        cats = [c for c in aggregate.ACTION_COLS
                if c in esub.columns and pd.to_numeric(esub[c], errors="coerce").fillna(0).abs().sum() > 0]
        for lane, c in enumerate(cats):
            vals = pd.to_numeric(esub[c], errors="coerce").fillna(0)
            mask = vals > 0
            if mask.any():
                ax1.scatter(esub.instance_index[mask], [lane] * int(mask.sum()),
                            s=14, color=f"C{lane}", alpha=0.75, edgecolor="none")
        ax1.set_yticks(range(len(cats)))
        ax1.set_yticklabels([aggregate.ACTION_LABEL[c] for c in cats], fontsize=8)
        ax1.set_ylim(-0.5, max(len(cats) - 0.5, 0.5))
        figures.add_drift_lines(ax1, gt)
    ax1.set_ylabel("Action")
    ax1.set_xlabel("Instance #")
    fig.tight_layout()
    figures.save_fig(fig, f"{block.lower()}_causality_{dataset}", subdir=f"{block.lower()}_timelines")
