"""E2: static (S1) vs adaptive (S2-S4) feature selection."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..common import figures, latex, ordering
from ..plots import alarms, bars, importance, timeseries
from ..tables import hypothesis, metrics
from ._shared import load_block_or_skip, write_rankings
from ..tables.hypothesis import Test

BLOCK = "E2"
ADAPTIVE = re.compile(r"\+S[234]$")

LOCAL_DRIFT = ("FeatureDrift", "LED")
GLOBAL_DRIFT = ("SEA", "Hyperplane", "RandomRBF")
# E2: 10 planned tests (thesis, Section 3.14.4).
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
    write_rankings(BLOCK, per_run)


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e2_kappa",
        (r"E2 adaptive feature selection: $\kappa$ per (variant, dataset). {agg} "
         r"Bold = best variant per dataset (column)."), rows="variant")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e2_accuracy",
        (r"E2 adaptive feature selection: accuracy in $[0,1]$ per (variant, dataset). {agg} "
         r"Bold = best variant per dataset (column)."), rows="variant")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e2_temporal_kappa",
        (r"E2 adaptive feature selection: temporal $\kappa$ per (variant, dataset). {agg} "
         r"Bold = best variant per dataset (column)."), rows="variant")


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
                 r"\emph{same-model baseline without feature selection}. Rows ARF+S$k$ are "
                 r"measured against vanilla ARF, rows SRP+S$k$ against vanilla SRP. Negative values indicate lower "
                 r"$\kappa$ than the no-selection baseline. The change relative to the static S1 strategy is the "
                 r"difference between a row and the S1 row of the same model."),
        label="tab:e2_delta_vs_raw", bold_max_per_row=False,
    )


def stability_table(summary: pd.DataFrame):
    pv = ordering.metric_pivot(BLOCK, summary, "feature_stability_mean",
                               index="variant", columns="dataset")
    std = ordering.metric_pivot(BLOCK, summary, "feature_stability_std",
                                index="variant", columns="dataset")
    latex.write_df_table(
        "tab_e2_stability", pv,
        caption=(r"E2 feature-set stability per (variant, dataset). Mean $\pm$ standard "
                 r"deviation over the five seeds."),
        label="tab:e2_stability", bold_max_per_row=False, std=std,
    )


def drift_response_table(summary: pd.DataFrame):
    columns = {
        "alarms": "drift_alarms_mean",
        "sel. changes": "selection_changes_mean",
        "rebuilds": "model_rebuilds_mean",
        "sel. count": "mean_selected_feature_count",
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
        caption=(r"E2 drift response per variant. Means over the block's datasets and seeds: drift "
                 r"alarms, selection changes (\emph{sel. changes}) and model rebuilds per run, mean "
                 r"selected-feature count (\emph{sel. count}) and feature-set stability."),
        label="tab:e2_drift_response",
    )


def plot_adaptive_vs_static(summary: pd.DataFrame):
    """Per dataset and selector, the better of the ARF and SRP variant (each marker is a best of 2,
    so no selector gains from having more variants than another)."""
    pv = ordering.metric_pivot(BLOCK, summary, "kappa_mean", index="variant", columns="dataset")
    if pv.empty:
        return
    figures.setup_style()
    s1_rows = [v for v in pv.index if v.endswith("S1")]
    raw_rows = [v for v in pv.index if not re.search(r"\+S\d$", v)]
    adaptive = {s: pv.loc[[v for v in pv.index if v.endswith("+" + s)]].max(axis=0)
                for s in ("S2", "S3", "S4") if any(v.endswith("+" + s) for v in pv.index)}
    if not s1_rows or not adaptive:
        return
    datasets = list(pv.columns)
    x = np.arange(len(datasets))
    s1_best = pv.loc[s1_rows].max(axis=0)

    fig, ax = plt.subplots(figsize=(10, 5.4))
    if raw_rows:
        raw_best = pv.loc[raw_rows].max(axis=0)
        ax.scatter(x, raw_best, color="C3", marker="_", s=420, linewidth=2.4, zorder=4,
                   label="no selection (raw ARF/SRP)")
        for xi, ds in enumerate(datasets):
            ax.plot([xi - 0.28, xi + 0.28], [raw_best[ds]] * 2, color="C3",
                    alpha=0.25, linewidth=1.0, zorder=1)
    ax.scatter(x, s1_best, color="grey", marker="o", s=80, zorder=3, label="S1 (static)")
    styles = {"S2": ("C2", "^", -0.12), "S3": ("C0", "s", 0.0), "S4": ("C4", "D", 0.12)}
    for s, best in adaptive.items():
        color, marker, dx = styles[s]
        ax.scatter(x + dx, best, color=color, marker=marker, s=60, zorder=3, label=f"{s} (adaptive)")
        for xi, ds in enumerate(datasets):
            ax.plot([xi, xi + dx], [s1_best[ds], best[ds]], color=color, alpha=0.25, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=25, ha="right")
    ax.set_ylabel(r"$\kappa$ (better of ARF and SRP)")
    ax.set_title("E2: no selection vs static (S1) vs adaptive (S2, S3, S4), better of ARF and SRP")
    fig.tight_layout()
    figures.legend_below(ax, ncol=5)
    figures.save_fig(fig, "e2_adaptive_vs_static")


def run():
    print("\n[E2] Adaptive feature selection")
    data = load_block_or_skip(BLOCK)
    if data is None:
        return
    summary = data["summary"]
    metric_tables(summary)
    delta_vs_raw_table(summary)
    stability_table(summary)
    drift_response_table(summary)
    metrics.resource_table(BLOCK, summary, "E2 adaptive feature selection")
    bars.plot_kappa_heatmap(BLOCK, summary, "e2_kappa_heatmap", (10, 7), 30, upright_y=True)
    plot_adaptive_vs_static(summary)
    bars.plot_feature_selection_overview(BLOCK, data["feature_selections"], summary)
    importance.plot_importance_heatmap(BLOCK, data["feature_importance"])
    timeseries.plot_selection_timeline(
        BLOCK, data["feature_selections"], variant_filter=lambda v: v.startswith("ARF+") and bool(ADAPTIVE.search(v)),
        feat_imp=data["feature_importance"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"], data["windows"])
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"], top_n=6)
    bars.plot_recovery(BLOCK, data["recovery_time"])
    hypothesis_tests(data)
