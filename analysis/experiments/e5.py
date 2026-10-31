"""E5: drift detector comparison."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import loaders
from ..common import figures, latex, ordering
from ..plots import adaptation, alarms, bars, timeseries
from ..tables import metrics, stats

BLOCK = "E5"


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e5_kappa",
        (r"E5 detectors: mean $\kappa$ per (variant, dataset). "
         r"Bold = best variant per dataset (column)."), rows="variant")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e5_accuracy",
        ("E5 detectors: mean accuracy per (variant, dataset). "
         "Bold = best variant per dataset (column)."), rows="variant")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e5_temporal_kappa",
        (r"E5 detectors: temporal $\kappa$ averaged over all evaluation windows, per "
         r"(variant, dataset). Bold = best variant per dataset (column)."), rows="variant")


def detector_ranking_table(summary: pd.DataFrame):
    """DA-ARF detectors ranked by mean kappa across datasets and seeds."""
    sub = summary[summary.model == "DA-ARF"] if "model" in summary.columns else summary
    if len(sub) == 0:
        sub = summary
    agg = sub.groupby("detector").agg(
        n_datasets=("dataset", "nunique"),
        mean_kappa=("kappa_mean", "mean"),
        mean_accuracy=("accuracy_mean", "mean"),
        mean_temporal_kappa=("kappa_temporal_windowed_mean", "mean"),
        mean_recovery=("recovery_time_mean", "mean"),
        mean_alarms=("drift_alarms_mean", "mean"),
    ).reset_index().sort_values("mean_kappa", ascending=False)
    agg.insert(0, "rank", range(1, len(agg) + 1))
    body = latex.df_to_booktabs(agg.set_index("rank"), ndigits=4, index_name="Rank")
    latex.write_table(
        "tab_e5_detector_ranking", body,
        caption=r"E5 detector ranking (DA-ARF variants): mean $\kappa$, accuracy, temporal $\kappa$, recovery, alarms.",
        label="tab:e5_detector_ranking",
    )


def plot_kappa_heatmap(summary: pd.DataFrame):
    pv = ordering.metric_pivot(BLOCK, summary, "kappa_mean", index="variant", columns="dataset")
    if pv.empty:
        return
    figures.setup_style()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(pv, annot=True, fmt=".3f", cmap="viridis", ax=ax, cbar_kws={"label": r"$\kappa$"})
    ax.set_title("E5: kappa heatmap (variants × datasets)")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Variant")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    figures.save_fig(fig, "e5_kappa_heatmap")


def run():
    print("\n[E5] Detector comparison")
    data = loaders.load_block(BLOCK)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print("  E5 summary missing, skipping")
        return
    drift_alarms = data["drift_alarms"]
    metric_tables(summary)
    detector_ranking_table(summary)
    metrics.resource_table(BLOCK, summary, "E5 detector comparison")
    plot_kappa_heatmap(summary)
    bars.plot_variant_scatter(
        summary, "drift_alarms_mean", "Mean drift alarms per run",
        "E5: alarms vs kappa per variant (lower-right = noisy, upper-left = quiet & accurate)",
        "e5_alarms_vs_kappa")
    if "recovery_time_mean" in summary.columns:
        bars.plot_variant_scatter(
            summary, "recovery_time_mean", "Mean recovery time (windows)",
            "E5: recovery vs kappa per variant (lower-right = fast recovery & accurate)",
            "e5_recovery_vs_kappa")
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    alarms.plot_alarm_counts(BLOCK, drift_alarms)
    alarms.plot_alarm_timeline(BLOCK, drift_alarms)
    alarms.plot_alarm_effectiveness(
        BLOCK, drift_alarms,
        title=(r"E5: accuracy recovered per alarm (box = distribution, "
               r"label = share of alarms gaining $\geq$ 1pp)"))
    metrics.alarm_effectiveness_table(
        BLOCK, drift_alarms, "tab_e5_alarm_effectiveness",
        caption=("E5 alarm effectiveness: change in window accuracy one window after each "
                 "detector alarm. \\emph{useful\\_pct} / \\emph{harmful\\_pct} are the shares "
                 "of alarms followed by a gain / loss of at least 1 percentage point."))
    bars.plot_recovery(BLOCK, data["recovery_time"])
    adaptation.plot_adaptation_stacked(BLOCK, data["adaptation_events"])
    adaptation.plot_adaptation_timeline(BLOCK, data["adaptation_events"])
    stats.write_stat_tables(BLOCK, data["stat_tests"],
                            posthoc_metrics=("kappa", "recovery_time", "kappa_temporal"))
