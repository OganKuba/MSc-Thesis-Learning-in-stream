"""Per-block result tables: metric pivots, resources, adaptation, alarms."""
from __future__ import annotations

import pandas as pd

from .. import config
from ..common import aggregate, latex, ordering


def metric_table(block: str, summary: pd.DataFrame, metric: str, name: str,
                 caption: str, rows: str = "dataset"):
    """Pivot of `metric`; rows='dataset' bolds per row, rows='variant' per column.

    With at most latex.STD_MAX_COLUMNS value columns each cell reads mean ± std over the seeds
    (the summary's matching *_std column). In the caption {agg} becomes the sentence on how a
    run's windows and the seeds are aggregated, {win} latex.WINDOWED and {seeds} the seed note.
    """
    index, columns = ("dataset", "variant") if rows == "dataset" else ("variant", "dataset")
    pv = ordering.metric_pivot(block, summary, metric, index=index, columns=columns)
    std_col = metric[:-len("_mean")] + "_std" if metric.endswith("_mean") else None
    std = None
    if std_col in summary.columns and pv.shape[1] <= latex.STD_MAX_COLUMNS:
        std = ordering.metric_pivot(block, summary, std_col, index=index, columns=columns)
    caption = (caption.replace("{agg}", latex.AGG_STD if std is not None else latex.AGG_MEAN)
               .replace("{win}", latex.WINDOWED)
               .replace("{seeds}", latex.SEEDS_STD if std is not None else latex.SEEDS_MEAN))
    latex.write_df_table(name, pv, caption=caption, label=f"tab:{name[4:]}",
                         bold_max_per_row=rows == "dataset", bold_max_per_col=rows != "dataset",
                         std=std)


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
        "κ": agg.kappa,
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
                 r"\emph{peak MB} is the mean per-run maximum of the sampled deep size "
                 r"(\texttt{sizeof}) of the components each variant uses: model and selector, the "
                 r"detector only if the variant reads its alarms, and the full-feature PiD discretiser "
                 r"and importance estimator for DA ensembles that use the importance; it needs no "
                 r"normalisation. RAM-Hours are "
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
    # Action names as defined in the thesis (Chapter 4 introduction); ext. = external DA-ARF channel.
    df.columns = ["Dataset", "Variant"] + [aggregate.ACTION_LABEL[c].replace("EXT_", "ext. ")
                                           for c in cats]
    df = df.set_index("Dataset")
    body = latex.df_to_booktabs(df, ndigits=0, index_name="Dataset")
    latex.write_table(name, body, caption=caption, label=f"tab:{name[4:]}")


def alarm_effectiveness_table(block: str, drift_alarms: pd.DataFrame, name: str,
                              caption: str):
    """Mean/median accuracy change after an alarm and useful/harmful shares."""
    df = aggregate.alarm_delta(drift_alarms)
    if df.empty:
        return
    keys = ["variant"]   # the variant name ends with its detector
    useful = aggregate.ALARM_USEFUL_DELTA
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["alarms"] = f"{len(g)}"
        row["mean Δacc"] = float(g.delta_acc.mean())
        row["median Δacc"] = float(g.delta_acc.median())
        row["useful %"] = 100.0 * float((g.delta_acc >= useful - 1e-9).mean())
        row["harmful %"] = 100.0 * float((g.delta_acc <= -useful + 1e-9).mean())
        rows.append(row)
    if not rows:
        return
    out = pd.DataFrame(rows)
    out["variant"] = pd.Categorical(out.variant, categories=ordering.ordered_variants(block, df),
                                    ordered=True)
    out = out.sort_values("useful %", ascending=False).set_index("variant")
    for c in ["useful %", "harmful %"]:
        out[c] = out[c].map(lambda x: f"{x:.1f}")
    body = latex.df_to_booktabs(out, ndigits=3, index_name="Variant")
    latex.write_table(name, body, caption=caption, label=f"tab:{name[4:]}")
