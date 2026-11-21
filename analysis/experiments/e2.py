"""E2: static (S1) vs adaptive (S2-S4) feature selection."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config, loaders
from ..common import figures, latex, ordering
from ..plots import alarms, bars, importance, timeseries
from ..tables import hypothesis, metrics, cd
from ..tables.hypothesis import Test

BLOCK = "E2"
ADAPTIVE = re.compile(r"\+S[234]$")

LOCAL_DRIFT = ("FeatureDrift", "LED")
GLOBAL_DRIFT = ("SEA", "Hyperplane", "RandomRBF")
# EXPERIMENTS_PLAN.md, E2: 10 planned tests.
TESTS = (
    [Test("H1", f"{m}+{s}", f"{m}+S1") for m in ["ARF", "SRP"] for s in ["S2", "S3", "S4"]]
    + [Test("H3 (local)", f"{m}+S4", f"{m}+S2", LOCAL_DRIFT, "local") for m in ["ARF", "SRP"]]
    + [Test("H3 (global)", f"{m}+S4", f"{m}+S2", GLOBAL_DRIFT, "global") for m in ["ARF", "SRP"]]
)


def hypothesis_tests(data: dict):
    per_run = hypothesis.per_run_metrics(BLOCK, data)
    res = hypothesis.run_family(per_run, TESTS, ["kappa"])
    hypothesis.write_hypothesis_table(
        BLOCK, res,
        caption_extra=(r"H3 predicts S4 $>$ S2 on local drift (FeatureDrift, LED) and no "
                       r"difference on global drift (SEA, Hyperplane, RandomRBF)."))
    hypothesis.write_friedman_tables(BLOCK, per_run, config.FAMILIES_BY_BLOCK[BLOCK])
    cd.write_cd_diagrams(BLOCK, per_run, config.FAMILIES_BY_BLOCK[BLOCK])


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e2_kappa",
        (r"E2 adaptive feature selection: mean $\kappa$ per (variant, dataset). "
         r"Bold = best variant per dataset (column)."), rows="variant")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e2_accuracy",
        ("E2 adaptive feature selection: mean accuracy per (variant, dataset). "
         "Bold = best variant per dataset (column)."), rows="variant")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e2_temporal_kappa",
        (r"E2: temporal $\kappa$ averaged over all evaluation windows, per "
         r"(variant, dataset). Bold = best variant per dataset (column)."), rows="variant")


def delta_vs_raw_table(summary: pd.DataFrame):
    """Kappa change of each selector against the same model without selection."""
    if "model" not in summary.columns:
        return
    raw_lookup = (summary[summary.selector.isna() | (summary.selector == "NONE")]
                  .groupby(["dataset", "model"]).kappa_mean.mean().reset_index())
    if raw_lookup.empty:
        return
    rows = []
    for _, r in summary.iterrows():
        base = raw_lookup[(raw_lookup.dataset == r.dataset) & (raw_lookup.model == r.model)]
        if len(base) == 0:
            continue
        rows.append({"variant": r.variant, "dataset": r.dataset,
                     "delta": r.kappa_mean - base.iloc[0].kappa_mean})
    if not rows:
        return
    delta_df = pd.DataFrame(rows).pivot(index="variant", columns="dataset", values="delta")
    keep = [v for v in ordering.ordered_variants(BLOCK, summary)
            if v in delta_df.index and not (delta_df.loc[v].abs() < 1e-12).all()]
    delta_df = delta_df.reindex(index=keep, columns=ordering.ordered_datasets(summary))
    latex.write_df_table(
        "tab_e2_delta_vs_raw", delta_df,
        caption=(r"E2 $\Delta\kappa$ of every feature-selection strategy against the "
                 r"\emph{same-model baseline without feature selection}: rows ARF+S$k$ are "
                 r"measured against raw ARF, rows SRP+S$k$ against raw SRP. E1 identified that "
                 r"baseline as the strongest reference. Negative means the selector costs more "
                 r"accuracy than it buys. The change relative to the static S1 strategy is the "
                 r"difference between a row and the S1 row of the same model."),
        label="tab:e2_delta_vs_raw", bold_max_per_row=False,
    )


def stability_table(summary: pd.DataFrame):
    pv = ordering.metric_pivot(BLOCK, summary, "feature_stability_mean",
                               index="variant", columns="dataset")
    latex.write_df_table(
        "tab_e2_stability", pv,
        caption="E2 feature-set stability per (variant, dataset).",
        label="tab:e2_stability", bold_max_per_row=False,
    )


def drift_response_table(summary: pd.DataFrame):
    columns = {
        "alarms": "drift_alarms_mean",
        "sel_changes": "selection_changes_mean",
        "sel_count": "mean_selected_feature_count",
        "stability": "feature_stability_mean",
    }
    rows = []
    for v in ordering.ordered_variants(BLOCK, summary):
        sub = summary[summary.variant == v]
        row = {"Variant": v}
        for out, col in columns.items():
            row[out] = sub[col].mean() if col in sub else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Variant")
    body = latex.df_to_booktabs(df, ndigits=3, index_name="Variant")
    latex.write_table(
        "tab_e2_drift_response", body,
        caption="E2 drift response per variant: mean drift alarms, selection changes, selected count, stability.",
        label="tab:e2_drift_response",
    )


def plot_kappa_heatmap(summary: pd.DataFrame):
    pv = ordering.metric_pivot(BLOCK, summary, "kappa_mean", index="variant", columns="dataset")
    if pv.empty:
        return
    figures.setup_style()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(pv, annot=True, fmt=".3f", cmap="viridis", ax=ax, cbar_kws={"label": r"$\kappa$"})
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Variant")
    ax.set_title("E2: kappa heatmap (variants × datasets)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    figures.save_fig(fig, "e2_kappa_heatmap")


def plot_adaptive_vs_static(summary: pd.DataFrame):
    """Best raw, best S1 and best adaptive kappa per dataset."""
    pv = ordering.metric_pivot(BLOCK, summary, "kappa_mean", index="variant", columns="dataset")
    if pv.empty:
        return
    figures.setup_style()
    s1_rows = [v for v in pv.index if v.endswith("S1")]
    adaptive_rows = [v for v in pv.index if ADAPTIVE.search(v)]
    raw_rows = [v for v in pv.index if not re.search(r"\+S\d$", v)]
    if not s1_rows or not adaptive_rows:
        return
    datasets = list(pv.columns)
    x = np.arange(len(datasets))
    s1_best = pv.loc[s1_rows].max(axis=0)
    adaptive = pv.loc[adaptive_rows].max(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5.4))
    if raw_rows:
        raw_best = pv.loc[raw_rows].max(axis=0)
        ax.scatter(x, raw_best, color="C3", marker="_", s=420, linewidth=2.4, zorder=4,
                   label="no selection (raw ARF/SRP)")
        for xi, ds in enumerate(datasets):
            ax.plot([xi - 0.28, xi + 0.28], [raw_best[ds]] * 2, color="C3",
                    alpha=0.25, linewidth=1.0, zorder=1)
    ax.scatter(x, s1_best, color="grey", marker="o", s=80, zorder=3, label="best S1 (static)")
    ax.scatter(x, adaptive, color="C2", marker="^", s=90, zorder=3,
               label="best adaptive (S2/S3/S4)")
    for xi, ds in enumerate(datasets):
        ax.plot([xi, xi], [s1_best[ds], adaptive[ds]], color="black", alpha=0.3, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=25, ha="right")
    ax.set_ylabel(r"Best $\kappa$")
    ax.set_title("E2: no selection vs static (S1) vs adaptive (S2/S3/S4) — best-of per dataset")
    fig.tight_layout()
    figures.legend_below(ax, ncol=3)
    figures.save_fig(fig, "e2_adaptive_vs_static")


def plot_selection_timeline(feat_sel: pd.DataFrame):
    """Selected feature indices over time for the adaptive variants (first seed)."""
    if feat_sel is None or len(feat_sel) == 0:
        return
    figures.setup_style()
    datasets = [d for d in ordering.per_dataset_targets(BLOCK, feat_sel) if d in feat_sel.dataset.unique()]
    for ds in datasets:
        sub = feat_sel[feat_sel.dataset == ds]
        adaptive = [v for v in ordering.ordered_variants(BLOCK, sub) if ADAPTIVE.search(v)]
        if not adaptive:
            continue
        adaptive = adaptive[:4]
        fig, axes = plt.subplots(len(adaptive), 1, figsize=(11, 1.6 * len(adaptive) + 1.2),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        max_feat = 0
        seed = sorted(sub.seed.unique())[0] if "seed" in sub.columns else None
        for v, ax in zip(adaptive, axes):
            vd = sub[sub.variant == v]
            if seed is not None:
                vd = vd[vd.seed == seed]
            vd = vd.sort_values("instance_index")
            for _, r in vd.iterrows():
                for f in loaders.parse_pipe_int(r.selected_features):
                    ax.plot(r.instance_index, f, "s", color="C0", markersize=2)
                    max_feat = max(max_feat, f)
            ax.set_ylabel(f"{v}\nfeat idx", fontsize=8)
            ax.set_ylim(-0.5, max(max_feat + 0.5, 1))
        axes[-1].set_xlabel("Instance #")
        fig.suptitle(f"E2: Selection timeline (seed={seed}) — {ds}")
        fig.tight_layout()
        figures.save_fig(fig, f"e2_selection_timeline_{ds}", subdir="e2_timelines")


def run():
    print("\n[E2] Adaptive feature selection")
    data = loaders.load_block(BLOCK)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print("  E2 summary missing, skipping")
        return
    metric_tables(summary)
    delta_vs_raw_table(summary)
    stability_table(summary)
    drift_response_table(summary)
    metrics.resource_table(BLOCK, summary, "E2 adaptive feature selection")
    plot_kappa_heatmap(summary)
    plot_adaptive_vs_static(summary)
    bars.plot_feature_selection_overview(BLOCK, data["feature_selections"])
    importance.plot_importance_heatmap(BLOCK, data["feature_importance"])
    plot_selection_timeline(data["feature_selections"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"])
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"], top_n=6)
    bars.plot_recovery(BLOCK, data["recovery_time"])
    hypothesis_tests(data)
