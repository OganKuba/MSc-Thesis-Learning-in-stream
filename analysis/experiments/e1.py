"""E1: baseline learners with and without static feature selection."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .. import config
from ..common import aggregate, latex, ordering
from ..plots import alarms, bars, importance, timeseries
from ..tables import hypothesis, metrics
from ._shared import load_block_or_skip, write_rankings
from ..tables.hypothesis import Test

BLOCK = "E1"
RESOURCE_VARIANTS = ["HT", "ARF", "SRP", "HT+S1", "ARF+S1", "SRP+S1"]
LEARNERS = ["HT", "ARF", "SRP", "HT+S1", "ARF+S1", "SRP+S1"]

# EXPERIMENTS_PLAN.md, E1: 18 planned tests.
TESTS = (
    [Test("Level 1", v, "NoChange") for v in LEARNERS]
    + [Test("Level 1", v, "Majority") for v in LEARNERS]
    + [Test("cost of S1 (RQ1)", f"{m}+S1", m) for m in ["HT", "ARF", "SRP"]]
    + [Test("base learners", a, b) for a, b in [("ARF", "SRP"), ("ARF", "HT"), ("SRP", "HT")]]
)
GROUPS = {"syn": config.SYNTHETIC_DATASETS, "real": config.REAL_DATASETS}


def hypothesis_tests(data: dict):
    per_run = hypothesis.per_run_metrics(BLOCK, data)
    res = hypothesis.run_family(per_run, TESTS, ["kappa"], groups=GROUPS)
    # kappa_temporal is descriptive (EXPERIMENTS_PLAN): same tests, no Holm.
    desc = hypothesis.run_family(per_run, [replace(t, holm=False) for t in TESTS],
                                 ["kappa_temporal"], groups=GROUPS)
    res = pd.concat([res, desc], ignore_index=True)
    hypothesis.write_hypothesis_table(
        BLOCK, res, extra_metrics=("kappa_temporal",), groups=tuple(GROUPS),
        caption_extra=(r"Tests 13--15 compare each learner with S1 against the same learner "
                       r"without selection (A = with S1). $\kappa_T$ is descriptive context."),
        compact_extra=(r"Tests 13--15 compare each learner with S1 against the same learner "
                       r"without selection (A = with S1)."))
    write_rankings(BLOCK, per_run)


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e1_baselines",
        r"E1 baselines: $\kappa$ ({win}) per (dataset, variant), {seeds}. Bold = best per row.")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e1_accuracy",
        r"E1 baselines: accuracy in $[0,1]$ ({win}) per (dataset, variant), {seeds}. "
        r"Bold = best per row.")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e1_temporal_kappa",
        r"E1 baselines: temporal $\kappa$ ({win}) per (dataset, variant), {seeds}.")


def resource_table(summary: pd.DataFrame):
    """RAM-Hours and throughput of the vanilla and S1 baselines per dataset."""
    cols = [c for c in ["ram_hours_gb_mean", "instances_mean", "throughput_mean", "peak_mb_mean",
                        "wall_ms_mean"]
            if c in summary.columns]
    if not cols:
        return
    base = summary[summary.variant.isin(RESOURCE_VARIANTS)]
    agg = base.groupby(["dataset", "variant"], as_index=False)[cols].mean()
    if "ram_hours_gb_mean" in agg.columns and "instances_mean" in agg.columns:
        agg["ram_hours_gb_mean"] = aggregate.ramh_per_100k(agg) / config.RAMH_SCALE

    rows = []
    for ds in ordering.ordered_datasets(agg):
        row = {"Dataset": ds}
        for v in RESOURCE_VARIANTS:
            d = agg[(agg.dataset == ds) & (agg.variant == v)]
            if len(d) == 0:
                row[f"{v} RAMh"] = np.nan
                row[f"{v} inst/s"] = np.nan
            else:
                ram = d.ram_hours_gb_mean.iloc[0] if "ram_hours_gb_mean" in d else np.nan
                row[f"{v} RAMh"] = ram * config.RAMH_SCALE
                thr = d.throughput_mean.iloc[0] if "throughput_mean" in d else np.nan
                row[f"{v} inst/s"] = "-" if pd.isna(thr) else f"{thr:.0f}"
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Dataset")
    body = latex.df_to_booktabs(df, ndigits=3, index_name="Dataset")
    # Two header rows: each variant over its RAMh and inst/s columns.
    lines = body.split("\n")
    lines[2:3] = [
        " & ".join([""] + [rf"\multicolumn{{2}}{{c}}{{{latex.escape(v)}}}" for v in RESOURCE_VARIANTS])
        + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(RESOURCE_VARIANTS))),
        " & ".join(["Dataset"] + ["RAMh", "inst/s"] * len(RESOURCE_VARIANTS)) + r" \\",
    ]
    body = "\n".join(lines)
    latex.write_table(
        "tab_e1_resources", body,
        caption=(
            r"E1 resource usage: RAM-Hours per 100k instances (in units of " + config.RAMH_UNIT_TEX
            + r", columns \emph{RAMh}, normalised because the streams differ in length) and "
            r"throughput (instances per second, columns \emph{inst/s}) for the vanilla and S1 "
            r"baseline models. "
            r"RAM-Hours are measured on the \texttt{sizeof} of the whole pipeline (model, and for S1 "
            r"the selector), not on the JVM heap."
        ),
        label="tab:e1_resources",
    )


def recovery_table(recovery: pd.DataFrame):
    agg = aggregate.recovery_table(recovery)
    if agg.empty or "mean_max_drop" not in agg.columns:
        return
    pv = agg.pivot(index="dataset", columns="variant", values="mean_max_drop")
    pv = pv.reindex(index=ordering.ordered_datasets(agg), columns=ordering.ordered_variants(BLOCK, agg))
    # Std over the seeds of each run's mean drop over the stream's known drifts.
    per_run = recovery.groupby(["dataset", "variant", "seed"]).max_drop.mean()
    std = per_run.groupby(["dataset", "variant"]).std().unstack("variant")
    fits = pv.shape[1] <= latex.STD_MAX_COLUMNS
    latex.write_df_table(
        "tab_e1_recovery", pv,
        caption=(r"E1 maximum accuracy drop (accuracy in $[0,1]$) after the known drifts per "
                 r"(dataset, variant), averaged over the drifts of a run, "
                 + (latex.SEEDS_STD if fits else latex.SEEDS_MEAN)
                 + r". Rows are the streams with known drift positions."),
        label="tab:e1_recovery", bold_max_per_row=False, std=std if fits else None,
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
    data = load_block_or_skip(BLOCK)
    if data is None:
        return
    summary = data["summary"]
    metric_tables(summary)
    resource_table(summary)
    summary_bars(summary)
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"], data["windows"])
    bars.plot_recovery(BLOCK, data["recovery_time"])
    recovery_table(data["recovery_time"])
    importance.plot_importance_heatmap(BLOCK, data["feature_importance"])
    hypothesis_tests(data)
