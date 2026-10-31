"""E1: baseline learners with and without static feature selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, loaders
from ..common import aggregate, latex, ordering
from ..plots import alarms, bars, importance, timeseries
from ..tables import metrics, stats

BLOCK = "E1"
RESOURCE_VARIANTS = ["HT", "ARF", "SRP", "HT+S1", "ARF+S1", "SRP+S1"]


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e1_baselines",
        r"E1 baselines: mean $\kappa$ per (dataset, variant). Bold = best per row.")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e1_accuracy",
        "E1 baselines: mean accuracy per (dataset, variant). Bold = best per row.")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e1_temporal_kappa",
        r"E1 baselines: temporal $\kappa$ averaged over all evaluation windows, per (dataset, variant).")


def resource_table(summary: pd.DataFrame):
    """RAM-Hours and throughput of the raw and S1 baselines per dataset."""
    cols = [c for c in ["ram_hours_gb_mean", "throughput_mean", "peak_mb_mean", "wall_ms_mean"]
            if c in summary.columns]
    if not cols:
        return
    base = summary[summary.variant.isin(RESOURCE_VARIANTS)]
    agg = base.groupby(["dataset", "variant"], as_index=False)[cols].mean()

    rows = []
    for ds in ordering.ordered_datasets(agg):
        row = {"Dataset": ds}
        for v in RESOURCE_VARIANTS:
            d = agg[(agg.dataset == ds) & (agg.variant == v)]
            if len(d) == 0:
                row[f"{v}-RAMh"] = np.nan
                row[f"{v}-thr"] = np.nan
            else:
                ram = d.ram_hours_gb_mean.iloc[0] if "ram_hours_gb_mean" in d else np.nan
                row[f"{v}-RAMh"] = ram * config.RAMH_SCALE
                thr = d.throughput_mean.iloc[0] if "throughput_mean" in d else np.nan
                row[f"{v}-thr"] = "-" if pd.isna(thr) else f"{thr:.0f}"
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Dataset")
    body = latex.df_to_booktabs(df, ndigits=3, index_name="Dataset")
    latex.write_table(
        "tab_e1_resources", body,
        caption=(
            r"E1 resource usage: RAM-Hours (in units of " + config.RAMH_UNIT_TEX
            + r", columns \emph{-RAMh}) and throughput (instances/sec, columns \emph{-thr}) for raw and "
            r"S1 baseline models. RAM-Hours are measured on the deep size of the learner "
            r"itself (MOA \texttt{measureByteSize}), not on the JVM heap."
        ),
        label="tab:e1_resources",
    )


def recovery_table(recovery: pd.DataFrame):
    agg = aggregate.recovery_table(recovery)
    if agg.empty or "mean_max_drop" not in agg.columns:
        return
    pv = agg.pivot(index="dataset", columns="variant", values="mean_max_drop")
    pv = pv.reindex(index=ordering.ordered_datasets(agg), columns=ordering.ordered_variants(BLOCK, agg))
    latex.write_df_table(
        "tab_e1_recovery", pv,
        caption="E1 mean max accuracy drop after drift per (dataset, variant).",
        label="tab:e1_recovery", bold_max_per_row=False,
    )


def summary_bars(summary: pd.DataFrame):
    bars.plot_metric_bar(
        BLOCK, summary, "kappa_mean", fname="e1_kappa_by_dataset",
        ylabel=r"Cohen's $\kappa$ (mean)",
        title="E1: Baseline kappa per dataset and variant")
    bars.plot_metric_bar(
        BLOCK, summary, "accuracy_mean", fname="e1_accuracy_by_dataset",
        ylabel="Accuracy (mean)",
        title="E1: Baseline accuracy per dataset and variant")
    bars.plot_metric_bar(
        BLOCK, summary, "kappa_temporal_windowed_mean", fname="e1_temporal_kappa",
        ylabel=r"Temporal $\kappa$ (mean)",
        title="E1: Temporal kappa per dataset and variant")


def run():
    print("\n[E1] Baseline analysis")
    data = loaders.load_block(BLOCK)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print("  E1 summary missing, skipping")
        return
    metric_tables(summary)
    resource_table(summary)
    summary_bars(summary)
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"])
    bars.plot_recovery(BLOCK, data["recovery_time"])
    recovery_table(data["recovery_time"])
    importance.plot_importance_heatmap(BLOCK, data["feature_importance"])
    stats.write_stat_tables(BLOCK, data["stat_tests"])
