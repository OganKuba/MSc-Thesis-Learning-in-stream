"""Per-block result tables: metric pivots, resources, adaptation, alarms."""
from __future__ import annotations

import pandas as pd

from .. import config
from ..common import aggregate, latex, ordering


def metric_table(block: str, summary: pd.DataFrame, metric: str, name: str,
                 caption: str, rows: str = "dataset"):
    """Pivot of `metric`; rows='dataset' bolds per row, rows='variant' per column."""
    if rows == "dataset":
        pv = ordering.metric_pivot(block, summary, metric, index="dataset", columns="variant")
        latex.write_df_table(name, pv, caption=caption, label=f"tab:{name[4:]}")
    else:
        pv = ordering.metric_pivot(block, summary, metric, index="variant", columns="dataset")
        latex.write_df_table(name, pv, caption=caption, label=f"tab:{name[4:]}",
                             bold_max_per_row=False, bold_max_per_col=True)


def resource_table(block: str, summary: pd.DataFrame, block_title: str):
    """Kappa against normalised RAM-Hours, peak memory and throughput per variant."""
    if summary is None or summary.empty or "ram_hours_gb_mean" not in summary.columns:
        return
    df = summary.copy()
    if "instances_mean" not in df.columns:
        return
    df["_ramh_norm"] = aggregate.ramh_per_100k(df)
    variants = ordering.ordered_variants(block, df)
    agg = df.groupby("variant").agg(
        kappa=("kappa_mean", "mean"),
        ramh=("_ramh_norm", "mean"),
        peak_mb=("peak_mb_mean", "mean"),
        throughput=("throughput_mean", "mean"),
    ).reindex([v for v in variants if v in df.variant.unique()])
    if agg.empty:
        return
    out = pd.DataFrame({
        "kappa": agg.kappa,
        "RAMh/100k": agg.ramh,
        "peak MB": agg.peak_mb,
        "inst/s": agg.throughput.map(lambda x: "-" if pd.isna(x) else f"{x:.0f}"),
    })
    out.index.name = "Variant"
    body = latex.df_to_booktabs(out, ndigits=3, index_name="Variant")
    name = f"tab_{block.lower()}_resources"
    latex.write_table(
        name, body,
        caption=(block_title + r": $\kappa$ against cost, averaged over the block's datasets. "
                 r"\emph{RAMh/100k} is RAM-Hours in " + config.RAMH_UNIT_TEX +
                 r" normalised to a 100k-instance stream (the raw metric integrates memory over "
                 r"time, so unnormalised it would mostly reflect how long each stream is); "
                 r"\emph{peak MB} is the deep size (\texttt{sizeof}) of the whole adaptive pipeline: "
                 r"model, selector and detector, plus the full-feature PiD discretiser and importance "
                 r"estimator for the DA ensembles; it needs no normalisation. RAM-Hours are "
                 r"measured on the same quantity."),
        label=f"tab:{name[4:]}",
    )


def adaptation_actions_table(events: pd.DataFrame, name: str, caption: str):
    """Summed adaptation action counters per (dataset, variant)."""
    agg = aggregate.adaptation_summary(events)
    if agg.empty:
        return
    cats = [c for c in aggregate.ACTION_COLS if c in agg.columns]
    if not cats:
        return
    df = agg.set_index(["dataset", "variant"])[cats].reset_index()
    df.columns = ["Dataset", "Variant"] + [c.replace("_count", "") for c in cats]
    df = df.set_index("Dataset")
    body = latex.df_to_booktabs(df, ndigits=0, index_name="Dataset")
    latex.write_table(name, body, caption=caption, label=f"tab:{name[4:]}")


def alarm_effectiveness_table(block: str, drift_alarms: pd.DataFrame, name: str,
                              caption: str):
    """Mean/median accuracy change after an alarm and useful/harmful shares."""
    df = aggregate.alarm_delta(drift_alarms)
    if df.empty:
        return
    keys = ["variant"] + (["detector"] if "detector" in df.columns else [])
    useful = aggregate.ALARM_USEFUL_DELTA
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["alarms"] = f"{len(g)}"
        row["mean_delta"] = float(g.delta_acc.mean())
        row["median_delta"] = float(g.delta_acc.median())
        row["useful_pct"] = 100.0 * float((g.delta_acc >= useful).mean())
        row["harmful_pct"] = 100.0 * float((g.delta_acc <= -useful).mean())
        rows.append(row)
    if not rows:
        return
    out = pd.DataFrame(rows)
    out["variant"] = pd.Categorical(out.variant, categories=ordering.ordered_variants(block, df),
                                    ordered=True)
    out = out.sort_values("useful_pct", ascending=False).set_index("variant")
    body = latex.df_to_booktabs(out, ndigits=3, index_name="Variant")
    latex.write_table(name, body, caption=caption, label=f"tab:{name[4:]}")
