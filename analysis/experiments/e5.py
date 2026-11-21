"""E5: drift detector comparison."""
from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np

from .. import config, loaders
from ..common import figures, latex, ordering
from ..plots import adaptation, alarms, bars, timeseries
from ..tables import detection, hypothesis, metrics, cd
from ..tables.hypothesis import Test

BLOCK = "E5"
SUDDEN = tuple(d for d, t in config.DRIFT_TYPE.items() if t == "sudden")
GRADUAL_INCREMENTAL = tuple(d for d, t in config.DRIFT_TYPE.items() if t in ("gradual", "incremental"))

# EXPERIMENTS_PLAN.md, E5: 12 planned tests (kappa; detection delay as a second column).
TESTS = (
    [Test("H2 (sudden)", f"{m}+HDDM_A", f"{m}+{d}", SUDDEN, "sudden")
     for m in config.E5_MODELS for d in ["ADWIN", "HDDM_W", "DDM"]]
    + [Test("H2 (grad./incr.)", f"{m}+ADWIN", f"{m}+{d}", GRADUAL_INCREMENTAL, "grad./incr.")
       for m in config.E5_MODELS for d in ["HDDM_A", "HDDM_W", "DDM"]]
)


def _model_of(variant: str) -> str:
    return variant.rsplit("+", 1)[0]


def _detector_of(variant: str) -> str:
    return variant.rsplit("+", 1)[1] if "+" in variant else ""


def detection_per_run(data: dict) -> pd.DataFrame:
    raw = hypothesis._runs_raw()
    if raw is None:
        return pd.DataFrame()
    runs = raw[(raw.block == BLOCK) & (raw.status == "OK")][["dataset", "variant", "seed", "instances"]]
    return detection.per_run_detection(data["drift_alarms"], runs)


def detection_table(det: pd.DataFrame):
    """Delay, false alarms and misses per model x drift type x detector (known drift positions only)."""
    if det is None or det.empty:
        return
    df = det.copy()
    df["model"] = df.variant.map(_model_of)
    df["detector"] = df.variant.map(_detector_of)
    df["drift type"] = df.dataset.map(config.DRIFT_TYPE)
    agg = (df.groupby(["model", "drift type", "detector"])
           .agg(delay_detected=("delay_detected", "mean"),
                delay_with_misses=("detection_delay", "mean"),
                false_alarms_10k=("false_alarms_per_10k", "mean"),
                miss_rate=("miss_rate", "mean"))
           .reset_index())
    order = {d: i for i, d in enumerate(config.DETECTORS)}
    types = {t: i for i, t in enumerate(config.DRIFT_TYPE_ORDER)}
    agg = agg.sort_values(["model", "drift type", "detector"],
                          key=lambda c: c.map(types) if c.name == "drift type"
                          else c.map(order) if c.name == "detector" else c)
    agg = agg.set_index("model")
    body = latex.df_to_booktabs(agg, ndigits=2, index_name="Model")
    latex.write_table(
        "tab_e5_detection", body,
        caption=(r"E5 detection quality on the streams with known drift positions (sudden: "
                 r"SEA-HiDyn, STAGGER-HiDyn; gradual: SEA-Grad). A drift is detected by the first "
                 r"global alarm within half a segment after its start (gradual: centre minus half "
                 r"the width). \emph{delay\_detected}: mean delay of detected drifts; "
                 r"\emph{delay\_with\_misses}: a missed drift counts with the window length; "
                 r"\emph{false\_alarms\_10k}: other alarms per 10\,000 instances; "
                 r"\emph{miss\_rate}: share of drifts without an alarm. Delays include the "
                 r"200-instance Level-2 window collected before the global alarm is raised."),
        label="tab:e5_detection")


def hypothesis_tests(data: dict, det: pd.DataFrame):
    per_run = hypothesis.per_run_metrics(BLOCK, data)
    if det is not None and not det.empty:
        per_run = per_run.merge(det[["dataset", "variant", "seed", "detection_delay"]],
                                on=["dataset", "variant", "seed"], how="left")
    res = hypothesis.run_family(per_run, TESTS, ["kappa", "detection_delay"])
    hypothesis.write_hypothesis_table(
        BLOCK, res, extra_metrics=("detection_delay",),
        caption_extra=(r"Delay (misses counted with the window length) exists only on the streams "
                       r"with known drift positions: SEA-HiDyn and STAGGER-HiDyn for tests 1--6, "
                       r"SEA-Grad for tests 7--12."))
    hypothesis.write_friedman_tables(BLOCK, per_run, config.FAMILIES_BY_BLOCK[BLOCK])
    cd.write_cd_diagrams(BLOCK, per_run, config.FAMILIES_BY_BLOCK[BLOCK])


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
    """Average rank (1 = best kappa) of each detector per DA model and drift type."""
    if summary is None or summary.empty:
        return
    df = summary.copy()
    df["model"] = df.variant.map(_model_of)
    df["detector"] = df.variant.map(_detector_of)
    df["drift type"] = df.dataset.map(config.DRIFT_TYPE)
    df = df.dropna(subset=["drift type"])
    df["rank"] = df.groupby(["model", "dataset"]).kappa_mean.rank(ascending=False, method="average")
    agg = (df.groupby(["model", "drift type", "detector"])
           .agg(avg_rank=("rank", "mean"), mean_kappa=("kappa_mean", "mean"),
                mean_alarms=("drift_alarms_mean", "mean"))
           .reset_index())
    types = {t: i for i, t in enumerate(config.DRIFT_TYPE_ORDER)}
    agg = agg.sort_values(["model", "drift type", "avg_rank"],
                          key=lambda c: c.map(types) if c.name == "drift type" else c)
    body = latex.df_to_booktabs(agg.set_index("model"), ndigits=3, index_name="Model")
    latex.write_table(
        "tab_e5_detector_ranking", body,
        caption=(r"E5 detector ranking per DA model and drift type: average rank of mean $\kappa$ "
                 r"over the datasets of that type (1 = best), mean $\kappa$ and mean alarms per run."),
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
    det = detection_per_run(data)
    detection_table(det)
    hypothesis_tests(data, det)
    metrics.resource_table(BLOCK, summary, "E5 detector comparison")
    plot_kappa_heatmap(summary)
    bars.plot_variant_scatter(
        summary, "drift_alarms_mean", "Mean drift alarms per run",
        "E5: alarms vs kappa per variant (lower-right = noisy & inaccurate, upper-left = quiet & accurate)",
        "e5_alarms_vs_kappa")
    if "recovery_time_mean" in summary.columns:
        bars.plot_variant_scatter(
            summary, "recovery_time_mean", "Mean recovery time (rows; datasets with known drifts)",
            "E5: recovery vs kappa per variant (upper-left = fast recovery & accurate)",
            "e5_recovery_vs_kappa")
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    alarms.plot_alarm_counts(BLOCK, drift_alarms, data["windows"])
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
