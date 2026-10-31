"""E3: DA-SRP / DA-ARF component ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import loaders
from ..common import figures, latex, ordering
from ..plots import adaptation, alarms, bars, importance, timeseries
from ..tables import metrics, stats

BLOCK = "E3"

# (row label, variant, reference variant) for the ablation delta table.
DELTA_COMPARISONS = [
    (f"{v} vs {ref}", v, ref)
    for v, ref in [
        ("SRP+S1", "SRP"),
        ("DA-SRP-A", "SRP"), ("DA-SRP-AB", "SRP"), ("DA-SRP-ABC", "SRP"),
        ("DA-SRP-A", "SRP+S1"), ("DA-SRP-AB", "SRP+S1"), ("DA-SRP-ABC", "SRP+S1"),
        ("ARF+S2", "ARF"),
        ("DA-ARF-A", "ARF"), ("DA-ARF-AB", "ARF"), ("DA-ARF-ABC", "ARF"),
        ("DA-ARF-A", "ARF+S2"), ("DA-ARF-AB", "ARF+S2"), ("DA-ARF-ABC", "ARF+S2"),
    ]
]


def _bold_max_cells(values) -> list[str]:
    """Format to 3 decimals and bold the row maximum."""
    arr = np.array(values, dtype=float)
    max_idx = -1 if np.all(np.isnan(arr)) else int(np.nanargmax(arr))
    cells = []
    for j, v in enumerate(values):
        txt = "-" if pd.isna(v) else f"{v:.3f}"
        cells.append(latex.bold(txt) if j == max_idx else txt)
    return cells


def ablation_tables(summary: pd.DataFrame):
    """Kappa per (dataset, variant) with a Mean row, plus the delta summary."""
    pv = ordering.metric_pivot(BLOCK, summary, "kappa_mean", index="dataset", columns="variant")
    if pv.empty:
        return

    lines = ["\\begin{tabular}{l" + "c" * len(pv.columns) + "}", "\\toprule",
             " & ".join(["Dataset"] + [latex.escape(c) for c in pv.columns]) + " \\\\",
             "\\midrule"]
    for ds, row in pv.iterrows():
        lines.append(" & ".join([latex.escape(ds)] + _bold_max_cells(row.values)) + " \\\\")
    mean_row = pv.mean(axis=0, skipna=True)
    lines += ["\\midrule",
              " & ".join(["Mean"] + _bold_max_cells(mean_row.values)) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    latex.write_table(
        "tab_e3_ablation", "\n".join(lines),
        caption=(r"E3 DA-SRP / DA-ARF ablation: mean $\kappa$ per (dataset, variant), with a "
                 r"Mean row averaging across the eight datasets. Bold = best per row."),
        label="tab:e3_ablation",
    )

    delta_rows = []
    for label, col, ref_col in DELTA_COMPARISONS:
        if col not in pv.columns or ref_col not in pv.columns:
            continue
        diff = (pv[col] - pv[ref_col]).dropna()
        if diff.empty:
            continue
        delta_rows.append({
            "Comparison": label,
            "mean": diff.mean(),
            "median": diff.median(),
            "std": diff.std(),
            "wins": f"{int((diff > 0).sum())}/{len(diff)}",
            "worst": diff.min(),
        })
    if delta_rows:
        deltas = pd.DataFrame(delta_rows).set_index("Comparison")
        body = latex.df_to_booktabs(deltas, ndigits=3, index_name="Comparison")
        latex.write_table(
            "tab_e3_ablation_deltas", body,
            caption=(r"E3 ablation summary: $\Delta\kappa$ against the raw and the "
                     r"feature-selection baseline, summarised over the "
                     + str(len(pv.index)) + r" datasets. \emph{wins} counts datasets with "
                     r"$\Delta\kappa>0$ and \emph{worst} is the largest loss on any single "
                     r"dataset. Read \emph{median} and \emph{wins} as the headline: "
                     r"$\Delta\kappa$ is not commensurable across streams of different "
                     r"difficulty, and with 8 datasets a single one can dominate the mean "
                     r"(SEA alone accounts for the whole positive mean of DA-SRP-AB vs SRP)."),
            label="tab:e3_ablation_deltas",
        )


def plot_event_counts(events: pd.DataFrame):
    """Total adaptation events per (dataset, variant)."""
    if events is None or len(events) == 0:
        return
    counts = events.groupby(["dataset", "variant"]).size().reset_index(name="events")
    figures.setup_style()
    counts["dataset"] = pd.Categorical(counts.dataset, categories=ordering.ordered_datasets(counts),
                                       ordered=True)
    counts["variant"] = pd.Categorical(counts.variant, categories=ordering.ordered_variants(BLOCK, counts),
                                       ordered=True)
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=counts, x="dataset", y="events", hue="variant", ax=ax, errorbar=None)
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Adaptation events (total over all seeds)")
    ax.set_title("E3: adaptation events per (dataset, variant)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    figures.short_legend(ax, ncol=2, title="Variant")
    fig.tight_layout()
    figures.save_fig(fig, "e3_adaptation_event_counts")


def run():
    print("\n[E3] DA-SRP / DA-ARF ablation")
    data = loaders.load_block(BLOCK)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print("  E3 summary missing, skipping")
        return
    events = data["adaptation_events"]
    ablation_tables(summary)
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e3_accuracy",
        "E3 ablation: mean accuracy per (dataset, variant).")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e3_temporal_kappa",
        r"E3 ablation: temporal $\kappa$ averaged over all evaluation windows, per (dataset, variant).")
    metrics.adaptation_actions_table(
        events, "tab_e3_adaptation_actions",
        "E3 adaptation events per (dataset, variant): KEEP / SURGICAL / FULL / NO\\_REPL plus ext counters.")
    metrics.resource_table(BLOCK, summary, "E3 DA-SRP / DA-ARF ablation")
    bars.plot_metric_bar(
        BLOCK, summary, "kappa_mean", fname="e3_ablation_bar",
        ylabel=r"$\kappa$ (mean)", title="E3: ablation kappa per (dataset, variant)")
    bars.plot_metric_bar(
        BLOCK, summary, "kappa_temporal_windowed_mean", fname="e3_temporal_kappa_bar",
        ylabel=r"Temporal $\kappa$ (mean)", title="E3: ablation temporal kappa per (dataset, variant)")
    adaptation.plot_adaptation_stacked(BLOCK, events)
    plot_event_counts(events)
    importance.plot_importance_evolution(
        BLOCK, data["feature_importance"], ["FeatureDrift", "NHTS", "Hyperplane", "NYCTaxi"])
    adaptation.plot_adaptation_timeline(BLOCK, events)
    adaptation.plot_learner_lanes(BLOCK, events)
    adaptation.plot_action_vs_overlap(
        BLOCK, events,
        title=("E3: what a DA-SRP learner does vs how many just-drifted features "
               "sit in its subspace"))
    timeseries.plot_selection_timeline(BLOCK, data["feature_selections"],
                                       variant_filter=lambda v: v.startswith("DA-"))
    for ds in ["FeatureDrift", "NYCTaxi"]:
        timeseries.plot_causality_overlay(BLOCK, data["windows"], data["drift_alarms"], events,
                                          dataset=ds, variant="DA-SRP-ABC")
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    bars.plot_recovery(BLOCK, data["recovery_time"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"])
    stats.write_stat_tables(BLOCK, data["stat_tests"],
                            posthoc_metrics=("kappa", "kappa_temporal", "recovery_time"))
