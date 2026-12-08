"""E3: DA-SRP / DA-ARF component ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config
from ..common import figures, latex, ordering
from ..plots import adaptation, alarms, bars, importance, timeseries
from ..tables import hypothesis, metrics
from ._shared import load_block_or_skip, write_rankings
from ..tables.hypothesis import Test

BLOCK = "E3"

MODELS = {"SRP": "DA-SRP", "ARF": "DA-ARF"}
REFERENCES = {m: [m, f"{m}+S1", f"{m}+S2", f"{m}+S4"] for m in MODELS}

# EXPERIMENTS_PLAN.md, E3: 13 planned tests + 1 descriptive (kappa; kappa_T and max drop as extra columns).
TESTS = (
    [t for m, da in MODELS.items() for t in (
        Test("H4: B helps", f"{da}-AB", f"{da}-A"),
        Test("H4: C helps", f"{da}-ABC", f"{da}-AB"))]
    + [Test("H4: DA vs ref.", f"{da}-AB", ref) for m, da in MODELS.items() for ref in REFERENCES[m]]
    # DA-ARF-0 (pools, no external reaction) separates the two parts of DA-ARF-A vs ARF.
    + [Test("H4: A (reaction) helps", "DA-ARF-A", "DA-ARF-0"),
       Test("H4: pools vs ARF", "DA-ARF-0", "ARF", holm=False)]
)
GROUPS = {"syn": config.SYNTHETIC_DATASETS, "real": config.REAL_DATASETS}
METRICS = ["kappa", "kappa_temporal", "recovery_max_drop"]

# (row label, variant, reference variant) for the ablation delta table: the same comparisons.
DELTA_COMPARISONS = [(f"{t.a} vs {t.b}", t.a, t.b) for t in TESTS]

# Per-dataset kappa timeseries show only the references and DA-AB, not all 14 lines.
TIMESERIES_VARIANTS = [v for m, da in MODELS.items() for v in REFERENCES[m] + [f"{da}-AB"]]


def hypothesis_tests(data: dict):
    per_run = hypothesis.per_run_metrics(BLOCK, data)
    res = hypothesis.run_family(per_run, TESTS, METRICS, groups=GROUPS)
    drop = res[res.metric == "recovery_max_drop"]
    drop_ds = [d for d in config.DATASET_ORDER
               if d in set(per_run.dropna(subset=["recovery_max_drop"]).dataset)]
    hypothesis.write_hypothesis_table(
        BLOCK, res, extra_metrics=("kappa_temporal", "recovery_max_drop"), groups=tuple(GROUPS),
        caption_extra=(r"W/T/L syn and real split the datasets for RQ5 (descriptive, no extra "
                       r"$p$-values)."),
        compact_extra=(r"Max drop exists only on the streams with known drift positions ("
                       + ", ".join(drop_ds) + rf", $n = {int(drop.n.max())}$)."))
    write_rankings(BLOCK, per_run)


def plot_ablation_bar(summary: pd.DataFrame):
    """Kappa per dataset, one panel per model family (references, A, AB, ABC)."""
    if summary is None or "kappa_mean" not in summary.columns:
        return
    figures.setup_style()
    fams = config.FAMILIES_BY_BLOCK[BLOCK]
    fig, axes = plt.subplots(len(fams), 1, figsize=(12, 4.2 * len(fams)), sharey=True, squeeze=False)
    for ax, (fam, variants) in zip(axes[:, 0], fams.items()):
        sub = summary[summary.variant.isin(variants)].copy()
        if sub.empty:
            continue
        sub["dataset"] = pd.Categorical(sub.dataset, categories=ordering.ordered_datasets(sub), ordered=True)
        sub["variant"] = pd.Categorical(sub.variant, categories=[v for v in variants
                                                                  if v in sub.variant.unique()], ordered=True)
        sns.barplot(data=sub, x="dataset", y="kappa_mean", hue="variant", ax=ax, errorbar=None)
        ax.set_title(f"{fam} family")
        ax.set_xlabel("")
        ax.set_ylabel(r"$\kappa$ (mean)")
        figures.short_legend(ax, ncol=1, title="Variant", loc="upper left", bbox_to_anchor=(1.01, 1.0))
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("E3: ablation kappa per dataset")
    fig.tight_layout()
    figures.save_fig(fig, "e3_ablation_bar")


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
        caption=(r"E3 DA-SRP / DA-ARF ablation: $\kappa$ (" + latex.WINDOWED + r") per (dataset, "
                 r"variant), " + latex.SEEDS_MEAN + r", with a Mean row averaging across the "
                 r"eight datasets. Bold = best per row."),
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
            caption=(r"E3 ablation summary: $\Delta\kappa$ of A$\to$AB, AB$\to$ABC and of DA-AB against "
                     r"its four references, summarised over the "
                     + str(len(pv.index)) + r" datasets. \emph{wins} counts datasets with "
                     r"$\Delta\kappa>0$ and \emph{worst} is the largest loss on any single "
                     r"dataset. Read \emph{median} and \emph{wins} as the headline: "
                     r"$\Delta\kappa$ is not commensurable across streams of different "
                     r"difficulty, and with 8 datasets a single one can dominate the mean. "
                     r"Rows follow the planned tests of Table~\ref{tab:e3_hypothesis_tests}."),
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
    data = load_block_or_skip(BLOCK)
    if data is None:
        return
    summary = data["summary"]
    events = data["adaptation_events"]
    ablation_tables(summary)
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e3_accuracy",
        r"E3 ablation: accuracy in $[0,1]$ ({win}) per (dataset, variant), {seeds}.")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e3_temporal_kappa",
        r"E3 ablation: temporal $\kappa$ ({win}) per (dataset, variant), {seeds}.")
    metrics.adaptation_actions_table(
        events, "tab_e3_adaptation_actions",
        "E3 adaptation actions per (dataset, variant), summed over the five seeds: KEEP / SURGICAL / "
        "FULL / NO\\_REPL, and ext.~KEEP / ext.~FULL of the external DA-ARF channel.")
    metrics.resource_table(BLOCK, summary, "E3 DA-SRP / DA-ARF ablation")
    plot_ablation_bar(summary)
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
                                       variant_filter=lambda v: v.startswith("DA-"),
                                       feat_imp=data["feature_importance"])
    for ds in ["FeatureDrift", "NYCTaxi"]:
        timeseries.plot_causality_overlay(BLOCK, data["windows"], data["drift_alarms"], events,
                                          dataset=ds, variant="DA-SRP-ABC")
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"], variants_only=TIMESERIES_VARIANTS)
    bars.plot_recovery(BLOCK, data["recovery_time"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"], data["windows"])
    hypothesis_tests(data)
