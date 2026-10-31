"""E4: Low vs high drift dynamics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config, loaders
from ..common import aggregate, figures, latex, ordering
from ..plots import adaptation, alarms, bars, timeseries
from ..tables import metrics, stats

BLOCK = "E4"


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e4_kappa",
        r"E4 high-dynamics: mean $\kappa$ per (dataset, variant). Bold = best per row.")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e4_accuracy",
        "E4 high-dynamics: mean accuracy per (dataset, variant).")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e4_temporal_kappa",
        r"E4 high-dynamics: temporal $\kappa$ averaged over all evaluation windows, per (dataset, variant).")


def dynamics_sensitivity_table(summary: pd.DataFrame):
    """Mean kappa per variant at Low vs HiDyn dynamics."""
    df = aggregate.add_generator_dynamics(summary)
    if df.dynamics.eq("").all():
        return
    table = {}
    for v in ordering.ordered_variants(BLOCK, df):
        sub = df[df.variant == v]
        table[v] = {}
        for dyn in config.DYNAMICS_ORDER:
            d = sub[sub.dynamics == dyn]
            table[v][dyn] = d.kappa_mean.mean() if len(d) else np.nan
    out = pd.DataFrame(table).T
    out = out.reindex([v for v in config.E4_VARIANT_ORDER if v in table])
    out = out.reindex(columns=config.DYNAMICS_ORDER)
    body = latex.df_to_booktabs(out, ndigits=3, index_name="Variant")
    latex.write_table(
        "tab_e4_dynamics_sensitivity", body,
        caption=r"E4: mean $\kappa$ per variant at Low vs HiDyn dynamics.",
        label="tab:e4_dynamics_sensitivity",
    )


def plot_kappa_by_dynamics(summary: pd.DataFrame):
    """Kappa per variant and dynamics, one panel per generator."""
    df = aggregate.add_generator_dynamics(summary)
    figures.setup_style()
    gens = sorted(df.generator.unique())
    fig, axes = plt.subplots(1, max(len(gens), 1),
                             figsize=(5 * max(len(gens), 1), 4.5),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, gen in zip(axes, gens):
        sub = df[df.generator == gen].copy()
        sub["dynamics"] = pd.Categorical(sub.dynamics, categories=config.DYNAMICS_ORDER, ordered=True)
        sub["variant"] = pd.Categorical(sub.variant, categories=ordering.ordered_variants(BLOCK, sub),
                                        ordered=True)
        sns.barplot(data=sub, x="dynamics", y="kappa_mean", hue="variant", ax=ax, errorbar=None)
        ax.set_title(gen)
        ax.set_xlabel("Dynamics")
        ax.set_ylabel(r"$\kappa$ (mean)")
    figures.figure_legend(fig, axes, ncol=3, title="Variant", y=0.91)
    fig.suptitle("E4: kappa per generator / dynamics / variant", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    figures.save_fig(fig, "e4_kappa_by_dynamics")


def run():
    print("\n[E4] High-dynamics scenarios")
    data = loaders.load_block(BLOCK)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print("  E4 summary missing, skipping")
        return
    events = data["adaptation_events"]
    metric_tables(summary)
    dynamics_sensitivity_table(summary)
    metrics.adaptation_actions_table(
        events, "tab_e4_adaptation_actions", "E4 adaptation events per (dataset, variant).")
    metrics.resource_table(BLOCK, summary, "E4 drift intensity")
    plot_kappa_by_dynamics(summary)
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"])
    bars.plot_recovery(BLOCK, data["recovery_time"])
    adaptation.plot_adaptation_stacked(BLOCK, events)
    adaptation.plot_adaptation_timeline(BLOCK, events)
    stats.write_stat_tables(BLOCK, data["stat_tests"],
                            posthoc_metrics=("kappa", "recovery_time", "kappa_temporal"))
