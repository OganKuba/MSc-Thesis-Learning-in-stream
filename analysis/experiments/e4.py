"""E4: drift intensity (H1): does the gain of adaptation over S1 grow from Low to HiDyn?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config, loaders
from ..common import aggregate, figures, latex, ordering
from ..plots import adaptation, alarms, bars, timeseries
from ..tables import hypothesis, metrics, cd

BLOCK = "E4"
MODELS = {"ARF": "DA-ARF-AB", "SRP": "DA-SRP-AB"}
FAMILIES = ["SEA", "FeatureDrift", "RandomRBF"]


def methods(model: str) -> list[str]:
    """Methods compared with model+S1: the two adaptive selectors and the DA ensemble."""
    return [f"{model}+S2", f"{model}+S4", MODELS[model]]


def metric_tables(summary: pd.DataFrame):
    metrics.metric_table(
        BLOCK, summary, "kappa_mean", "tab_e4_kappa",
        r"E4 drift intensity: mean $\kappa$ per (dataset, variant). Bold = best per row.")
    metrics.metric_table(
        BLOCK, summary, "accuracy_mean", "tab_e4_accuracy",
        "E4 drift intensity: mean accuracy per (dataset, variant).")
    metrics.metric_table(
        BLOCK, summary, "kappa_temporal_windowed_mean", "tab_e4_temporal_kappa",
        r"E4 drift intensity: temporal $\kappa$ averaged over all evaluation windows, per (dataset, variant).")


def _with_dynamics(per_run: pd.DataFrame) -> pd.DataFrame:
    df = aggregate.add_generator_dynamics(per_run)
    return df[df.dynamics.isin(config.DYNAMICS_ORDER)]


def deltas(per_run: pd.DataFrame, method: str, reference: str) -> pd.DataFrame:
    """Per (family, dynamics, seed): kappa(method) - kappa(reference)."""
    df = _with_dynamics(per_run)
    a = df[df.variant == method][["generator", "dynamics", "seed", "kappa"]]
    b = df[df.variant == reference][["generator", "dynamics", "seed", "kappa"]]
    m = a.merge(b, on=["generator", "dynamics", "seed"], suffixes=("_m", "_r"))
    m["delta"] = m.kappa_m - m.kappa_r
    return m[["generator", "dynamics", "seed", "delta"]]


def interaction(per_run: pd.DataFrame, method: str, reference: str,
                families: list[str] | None = None) -> pd.DataFrame:
    """Per (family, seed): delta at HiDyn minus delta at Low."""
    d = deltas(per_run, method, reference)
    if families is not None:
        d = d[d.generator.isin(families)]
    pv = d.pivot_table(index=["generator", "seed"], columns="dynamics", values="delta")
    if not set(config.DYNAMICS_ORDER) <= set(pv.columns):
        return pd.DataFrame(columns=["generator", "seed", "Low", "HiDyn"])
    return pv[config.DYNAMICS_ORDER].dropna().reset_index()


def hypothesis_tests(per_run: pd.DataFrame):
    """Tests 1-6 (Holm): H1 interaction vs S1 over 3 families x 5 seeds.
    Tests 7-8 (descriptive, n = 5 seeds): H4 interaction of DA-AB vs no selection on FeatureDrift."""
    plan = [("H1", m, x, f"{m}+S1", None, "3 families", True)
            for m in MODELS for x in methods(m)]
    plan += [("H4 (feature drift)", m, MODELS[m], m, ["FeatureDrift"], "FeatureDrift", False)
             for m in MODELS]
    rows = []
    for i, (hyp, _m, a, b, fams, label, use_holm) in enumerate(plan, start=1):
        it = interaction(per_run, a, b, fams)
        row = {"test": i, "hypothesis": hyp, "a": a, "b": b, "data": label, "metric": "kappa",
               "holm": use_holm}
        if it.empty:
            row.update({"n": 0, "median_delta": np.nan, "r": np.nan, "p": np.nan, "wtl": "-"})
        else:
            row.update(hypothesis.paired_test(it.HiDyn.values, it.Low.values))
            fam_mean = (it.HiDyn - it.Low).groupby(it.generator).mean()
            row["wtl"] = (hypothesis.wtl(fam_mean, "kappa") if use_holm
                          else f"{int(((it.HiDyn - it.Low) > 0).sum())}/{len(it)} seeds $>$ 0")
        rows.append(row)
    res = pd.DataFrame(rows)
    res["p_holm"] = np.nan
    mask = res.holm
    res.loc[mask, "p_holm"] = hypothesis.holm(res.loc[mask, "p"].tolist())
    hypothesis.write_hypothesis_table(
        BLOCK, res,
        caption_extra=(r"Here the tested quantity is the interaction "
                       r"$(\kappa_A-\kappa_B)_{\mathrm{HiDyn}}-(\kappa_A-\kappa_B)_{\mathrm{Low}}$ per "
                       r"(family, seed); H1 predicts it is positive. W/T/L counts families (tests "
                       r"1--6). Tests 7--8 have only 5 pairs (smallest attainable $p$ = 0.0625) and "
                       r"are descriptive, outside the Holm family."))


def dynamics_sensitivity_table(per_run: pd.DataFrame):
    """Delta kappa vs S1 and vs no selection at Low and HiDyn, per family and method."""
    rows = []
    for m in MODELS:
        for fam in FAMILIES:
            for x in [f"{m}+S1"] + methods(m):
                row = {"Family": fam, "Method": x}
                for ref, tag in [(f"{m}+S1", "vs S1"), (m, "vs none")]:
                    if x == ref:
                        for dyn in config.DYNAMICS_ORDER + ["diff"]:
                            row[f"{tag} {dyn}"] = np.nan
                        continue
                    d = deltas(per_run, x, ref)
                    d = d[d.generator == fam].groupby("dynamics").delta.mean()
                    lo, hi = d.get("Low", np.nan), d.get("HiDyn", np.nan)
                    row[f"{tag} Low"], row[f"{tag} HiDyn"], row[f"{tag} diff"] = lo, hi, hi - lo
                rows.append(row)
    df = pd.DataFrame(rows)
    if df.drop(columns=["Family", "Method"]).isna().all().all():
        return
    df = df.set_index("Family")
    body = latex.df_to_booktabs(df, ndigits=3, index_name="Family")
    latex.write_table(
        "tab_e4_dynamics_sensitivity", body,
        caption=(r"E4: mean $\Delta\kappa$ of each method against the same model with S1 and "
                 r"against the same model without selection, at Low and HiDyn dynamics; "
                 r"\emph{diff} = HiDyn $-$ Low (H1 predicts diff $>$ 0 against S1)."),
        label="tab:e4_dynamics_sensitivity")


def plot_kappa_by_dynamics(per_run: pd.DataFrame):
    """Delta kappa vs S1 at Low and HiDyn; rows = model, columns = family."""
    rows = []
    for m in MODELS:
        for x in methods(m):
            d = deltas(per_run, x, f"{m}+S1")
            d = d.groupby(["generator", "dynamics"], as_index=False).delta.mean()
            d["model"], d["method"] = m, x.replace(m + "+", "").replace("DA-" + m + "-", "DA-")
            rows.append(d)
    if not rows:
        return
    df = pd.concat(rows)
    if df.empty:
        return
    figures.setup_style()
    fams = [f for f in FAMILIES if f in df.generator.unique()]
    fig, axes = plt.subplots(len(MODELS), len(fams), figsize=(4.2 * len(fams), 3.4 * len(MODELS)),
                             sharey=True, squeeze=False)
    for i, m in enumerate(MODELS):
        for j, fam in enumerate(fams):
            ax = axes[i][j]
            sub = df[(df.model == m) & (df.generator == fam)].copy()
            sub["dynamics"] = pd.Categorical(sub.dynamics, categories=config.DYNAMICS_ORDER, ordered=True)
            sns.barplot(data=sub, x="method", y="delta", hue="dynamics", ax=ax, errorbar=None,
                        order=["S2", "S4", "DA-AB"])
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"{m} — {fam}")
            ax.set_xlabel("")
            ax.set_ylabel(r"$\Delta\kappa$ vs " + f"{m}+S1" if j == 0 else "")
    figures.figure_legend(fig, axes.ravel(), ncol=2, title="Dynamics", y=0.95)
    fig.suptitle(r"E4: gain over S1 at Low and HiDyn dynamics", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    figures.save_fig(fig, "e4_kappa_by_dynamics")


def resource_table(summary: pd.DataFrame):
    """Kappa, RAM-Hours and throughput per method, plus the cost ratio to S1 at Low and HiDyn."""
    if summary is None or "ram_hours_gb_mean" not in summary.columns or "instances_mean" not in summary.columns:
        return
    df = aggregate.add_generator_dynamics(summary)
    df["_ramh"] = aggregate.ramh_per_100k(df)
    by = df.groupby(["variant", "dynamics"]).agg(ramh=("_ramh", "mean"), thr=("throughput_mean", "mean"),
                                                 kappa=("kappa_mean", "mean"))
    rows = []
    for v in ordering.ordered_variants(BLOCK, df):
        model = "ARF" if "ARF" in v else "SRP"
        s1 = f"{model}+S1"
        row = {"Variant": v,
               "kappa": df[df.variant == v].kappa_mean.mean(),
               "RAMh/100k": df[df.variant == v]._ramh.mean(),
               "inst/s": df[df.variant == v].throughput_mean.mean()}
        for dyn in config.DYNAMICS_ORDER:
            try:
                row[f"RAMh ×S1 {dyn}"] = by.loc[(v, dyn), "ramh"] / by.loc[(s1, dyn), "ramh"]
                row[f"time ×S1 {dyn}"] = by.loc[(s1, dyn), "thr"] / by.loc[(v, dyn), "thr"]
            except KeyError:
                row[f"RAMh ×S1 {dyn}"] = row[f"time ×S1 {dyn}"] = np.nan
        rows.append(row)
    if not rows:
        return
    out = pd.DataFrame(rows).set_index("Variant")
    out["inst/s"] = out["inst/s"].map(lambda x: "-" if pd.isna(x) else f"{x:.0f}")
    body = latex.df_to_booktabs(out, ndigits=2, index_name="Variant").replace("×", r"$\times$")
    latex.write_table(
        "tab_e4_resources", body,
        caption=(r"E4 drift intensity: $\kappa$ against cost, averaged over the block's datasets. "
                 r"\emph{RAMh/100k} is RAM-Hours in " + config.RAMH_UNIT_TEX
                 + r" normalised to a 100k-instance stream. The $\times$S1 columns give the cost "
                 r"relative to the same model with S1 at each dynamics level, as a ratio of means: "
                 r"the method's mean over the datasets of that level divided by the S1 mean "
                 r"(RAM-Hours ratio; time ratio = S1 mean throughput / method mean throughput), for "
                 r"RQ1's question whether the gain justifies the overhead."),
        label="tab:e4_resources")


def run():
    print("\n[E4] Drift intensity")
    data = loaders.load_block(BLOCK)
    summary = data["summary"]
    if summary is None or len(summary) == 0:
        print("  E4 summary missing, skipping")
        return
    events = data["adaptation_events"]
    per_run = hypothesis.per_run_metrics(BLOCK, data)
    metric_tables(summary)
    dynamics_sensitivity_table(per_run)
    hypothesis_tests(per_run)
    metrics.adaptation_actions_table(
        events[events.variant.str.startswith("DA-")] if events is not None and len(events) else events,
        "tab_e4_adaptation_actions", "E4 adaptation events per (dataset, variant), DA-*-AB only.")
    resource_table(summary)
    plot_kappa_by_dynamics(per_run)
    timeseries.plot_kappa_timeseries(BLOCK, data["windows"])
    alarms.plot_alarm_counts(BLOCK, data["drift_alarms"], data["windows"])
    bars.plot_recovery(BLOCK, data["recovery_time"])
    adaptation.plot_adaptation_stacked(BLOCK, events)
    adaptation.plot_adaptation_timeline(BLOCK, events)
    # Appendix: rankings within each model family and the all-pairs tables.
    hypothesis.write_friedman_tables(BLOCK, per_run, config.FAMILIES_BY_BLOCK[BLOCK])
    cd.write_cd_diagrams(BLOCK, per_run, config.FAMILIES_BY_BLOCK[BLOCK])
