"""Cross-experiment synthesis over master_summary.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .. import config, loaders
from ..common import aggregate, figures, latex, ordering


def _classify_dataset(name: str) -> str:
    base = name.rsplit("-", 1)[0]
    if base in config.SYNTHETIC_DATASETS or name in config.SYNTHETIC_DATASETS:
        return "synthetic"
    if name in config.REAL_DATASETS:
        return "real"
    return "other"


def _ensure_master(master: pd.DataFrame | None,
                   per_block: dict[str, dict]) -> pd.DataFrame:
    """master_summary.csv, or the per-block summaries concatenated."""
    if master is not None and len(master):
        # Control blocks (e.g. E2R) are not part of the cross-block synthesis.
        return master[master.block.isin(config.BLOCKS)].copy() if "block" in master.columns else master.copy()
    parts = []
    for block, data in per_block.items():
        s = data.get("summary")
        if s is None or len(s) == 0:
            continue
        df = s.copy()
        if "block" not in df.columns:
            df["block"] = block
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def dedupe_runs(master: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, variant): the same configuration run in several blocks (e.g. ARF in
    E1, E2 and E3, with the same seeds) is bit-identical and must count once in cross-block means."""
    if master.empty:
        return master
    return master.drop_duplicates(["dataset", "variant"], keep="first").reset_index(drop=True)


def common_scope(master: pd.DataFrame, ref_datasets) -> tuple[pd.DataFrame, list[str]]:
    """Rows on the reference datasets, for variants that have a kappa on all of them.

    Variant means over this frame run over the same datasets and are comparable head-to-head.
    Returns the frame and the sorted dataset list.
    """
    ref = set(ref_datasets) & set(master.dataset) if len(master) else set()
    if not ref or "kappa_mean" not in master.columns:
        return master.iloc[0:0], []
    sub = master[master.dataset.isin(ref)].dropna(subset=["kappa_mean"])
    covered = sub.groupby("variant").dataset.nunique()
    keep = covered[covered == len(ref)].index
    sub = sub[sub.variant.isin(keep)]
    dropped = sorted(set(master.variant) - set(keep))
    if dropped:
        print(f"  [cross] variants not run on all {len(ref)} common datasets, left out: {dropped}")
    return sub, [d for d in config.DATASET_ORDER if d in ref] + sorted(ref - set(config.DATASET_ORDER))


def _scope_text(datasets: list[str]) -> str:
    return (f"means over the {len(datasets)} datasets all listed variants were run on ("
            + ", ".join(datasets) + "). Variants missing on any of them are left out")


def table_best_methods(master: pd.DataFrame, e1_summary: pd.DataFrame | None):
    if master.empty:
        return
    df = master.copy()
    if "kappa_mean" not in df.columns:
        return

    base = pd.Series(dtype=float)
    if e1_summary is not None and "variant" in e1_summary.columns:
        ht = e1_summary[e1_summary.variant == "HT"]
        base = ht.groupby("dataset").kappa_mean.mean()

    rows = []
    for ds, g in df.groupby("dataset"):
        idx = g.kappa_mean.idxmax()
        if pd.isna(idx):
            continue
        best = g.loc[idx]
        delta = best.kappa_mean - base.get(ds, np.nan) if len(base) else np.nan
        rows.append({
            "Dataset": ds,
            "Best variant": best.variant,
            "Block": best.get("block", "?"),
            "κ": best.kappa_mean,
            "Δκ vs HT": delta,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return
    order = [d for d in config.DATASET_ORDER if d in out.Dataset.unique()] + \
            [d for d in out.Dataset.unique() if d not in config.DATASET_ORDER]
    out["Dataset"] = pd.Categorical(out.Dataset, categories=order, ordered=True)
    out = out.sort_values("Dataset").set_index("Dataset")
    body = latex.df_to_booktabs(out, ndigits=3, index_name="Dataset")
    latex.write_table(
        "tab_cross_best_methods", body,
        caption=(r"Best variant per dataset across E1--E5 by mean $\kappa$, with $\Delta\kappa$ "
                 r"against vanilla HT (E1)."),
        label="tab:cross_best_methods",
    )


def table_resource_vs_kappa(master: pd.DataFrame, datasets: list[str]):
    if (master.empty or "ram_hours_gb_mean" not in master.columns
            or "instances_mean" not in master.columns):
        return
    df = master.copy()
    df["ramh_per_100k"] = aggregate.ramh_per_100k(df)
    agg = df.groupby("variant").agg(
        kappa=("kappa_mean", "mean"),
        ramh_per_100k=("ramh_per_100k", "mean"),
        thr=("throughput_mean", "mean"),
    ).reset_index().sort_values("kappa", ascending=False)
    agg["thr"] = agg["thr"].map(lambda x: "-" if pd.isna(x) else f"{x:.0f}")
    agg = agg.rename(columns={"kappa": "κ", "ramh_per_100k": "RAMh/100k", "thr": "inst/s"})
    body = latex.df_to_booktabs(agg.set_index("variant"),
                                       ndigits=4, index_name="Variant")
    latex.write_table(
        "tab_cross_resource_vs_kappa", body,
        caption=(
            r"Cross-experiment: mean $\kappa$, RAM-Hours and throughput per variant. RAM-Hours are "
            r"per 100k instances (in units of " + config.RAMH_UNIT_TEX + r", column "
            r"\emph{RAMh/100k}), throughput in instances per second (column \emph{inst/s}). "
            r"Values are " + _scope_text(datasets) + ". Each (dataset, variant) "
            r"run counts once even if several blocks contain it."
        ),
        label="tab:cross_resource_vs_kappa",
    )


# Labels moved off points that nearly coincide with a neighbour: (dx, dy in points, alignment).
PARETO_LABEL_OFFSETS = {"ARF": (28, -30, "left"), "DA-ARF-A": (5, -11, "left")}
# Labels far enough from their point to need a connecting arrow.
PARETO_LABEL_ARROWS = {"ARF"}


def plot_pareto(master: pd.DataFrame, datasets: list[str]):
    figures.setup_style()
    if (master.empty or "ram_hours_gb_mean" not in master.columns
            or "instances_mean" not in master.columns):
        return
    df = master.copy()
    df["ramh_per_100k"] = aggregate.ramh_per_100k(df)
    agg = df.groupby("variant").agg(
        kappa=("kappa_mean", "mean"),
        ramh_per_100k=("ramh_per_100k", "mean"),
    ).reset_index()
    agg = agg[agg.ramh_per_100k > 0]
    agg = agg[~agg.variant.isin(["NoChange", "Majority"])]
    if len(agg) == 0:
        return
    pareto = []
    sorted_df = agg.sort_values("ramh_per_100k")
    best_kappa = -np.inf
    for _, r in sorted_df.iterrows():
        if r.kappa > best_kappa:
            pareto.append(r.variant)
            best_kappa = r.kappa
    fig, ax = plt.subplots(figsize=(9, 6))
    palette = sns.color_palette(config.PALETTE, n_colors=len(agg))
    for color, (_, r) in zip(palette, agg.iterrows()):
        marker = "*" if r.variant in pareto else "o"
        size = 200 if r.variant in pareto else 90
        # Circles above stars, so a dominated point hidden under a Pareto star stays visible.
        ax.scatter(r.ramh_per_100k, r.kappa, s=size, marker=marker, color=color,
                   edgecolor="black", linewidth=0.6, zorder=3 if r.variant in pareto else 4)
        dx, dy, ha = PARETO_LABEL_OFFSETS.get(r.variant, (5, 4, "left"))
        arrow = (dict(arrowstyle="-", color="grey", lw=0.6)
                 if r.variant in PARETO_LABEL_ARROWS else None)
        ax.annotate(r.variant, (r.ramh_per_100k, r.kappa), fontsize=8, alpha=0.9,
                    xytext=(dx, dy), textcoords="offset points", ha=ha, arrowprops=arrow)
    front = agg[agg.variant.isin(pareto)].sort_values("ramh_per_100k")
    ax.plot(front.ramh_per_100k, front.kappa, color="grey", linestyle="--", alpha=0.6, zorder=2)
    ax.set_xscale("log")
    ax.set_xlabel(r"RAM-Hours per 100k instances ($10^{-6}$ GB$\cdot$h, log scale)")
    ax.set_ylabel(r"Mean $\kappa$")
    ax.set_title(r"Cross-experiment Pareto: $\kappa$ vs RAMh/100k (★ = Pareto-optimal)"
                 f"\nmeans over the {len(datasets)} common datasets", fontsize=11)
    fig.tight_layout()
    figures.save_fig(fig, "cross_pareto_front")


def plot_synthetic_vs_real(master: pd.DataFrame, datasets: list[str]):
    figures.setup_style()
    if master.empty:
        return
    df = master.copy()
    df["type"] = df.dataset.map(_classify_dataset)
    agg = df.groupby(["variant", "type"]).kappa_mean.mean().unstack("type")
    if "synthetic" not in agg.columns or "real" not in agg.columns:
        return
    agg = agg.dropna()
    if len(agg) == 0:
        return
    fig, ax = plt.subplots(figsize=(9, 7))
    # The palette has 10 colours: each further group of 10 variants gets its own marker.
    markers = ["o", "s", "^", "D"]
    n_col = len(config.PALETTE)
    for i, (m, r) in enumerate(agg.iterrows()):
        ax.scatter(r["synthetic"], r["real"], s=120, color=config.PALETTE[i % n_col],
                   marker=markers[(i // n_col) % len(markers)],
                   edgecolor="black", linewidth=0.5, label=m)
    lim_lo = min(agg.min().min(), 0)
    lim_hi = max(agg.max().max(), 1)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", alpha=0.4, label="equal")
    ax.set_xlabel(r"Mean $\kappa$ on synthetic")
    ax.set_ylabel(r"Mean $\kappa$ on real")
    ax.set_title("Cross-experiment generalization: synthetic vs real\n"
                 f"(means over the {len(datasets)} common datasets)", fontsize=11)
    figures.legend_below(ax, ncol=4, title="Variant")
    fig.tight_layout()
    figures.save_fig(fig, "cross_synthetic_vs_real")


def plot_rq_summary(per_block: dict[str, dict]):
    figures.setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    ax = axes[0][0]
    e1 = per_block["E1"].get("summary")
    if e1 is not None and len(e1):
        df = e1.copy()
        df["dataset"] = pd.Categorical(df.dataset,
                                       categories=ordering.ordered_datasets(df),
                                       ordered=True)
        df["variant"] = pd.Categorical(df.variant,
                                       categories=ordering.ordered_variants("E1", df),
                                       ordered=True)
        sns.barplot(data=df, x="dataset", y="kappa_mean", hue="variant", ax=ax, errorbar=None)
        ax.set_title("E1: baselines (cost of S1, basis of RQ1)")
        ax.set_ylabel(r"$\kappa$")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        figures.legend_below(ax, ncol=2, title="Variant")

    ax = axes[0][1]
    e2 = per_block["E2"].get("summary")
    if e2 is not None and len(e2):
        df = e2.copy()
        s1 = df[df.variant.str.endswith("S1")].groupby("dataset").kappa_mean.max()
        adp = df[df.variant.str.contains(r"\+S[234]$", regex=True)].groupby("dataset").kappa_mean.max()
        common = [d for d in config.DATASET_ORDER if d in s1.index and d in adp.index]
        x = np.arange(len(common))
        ax.bar(x - 0.18, [s1[d] for d in common], width=0.35, label="best S1")
        ax.bar(x + 0.18, [adp[d] for d in common], width=0.35, label="best S2/S3/S4")
        ax.set_xticks(x)
        ax.set_xticklabels(common, rotation=30, ha="right")
        ax.set_ylabel(r"$\kappa$")
        ax.set_title("E2: adaptive vs static selection (RQ3, RQ1)")
        figures.legend_below(ax, ncol=2)

    ax = axes[0][2]
    e3 = per_block["E3"].get("summary")
    if e3 is not None and len(e3):
        means = e3.groupby("variant").kappa_mean.mean()
        order = [v for v in config.E3_VARIANT_ORDER if v in means.index]
        ax.bar(order, means[order],
               color=sns.color_palette(config.PALETTE, len(order)))
        ax.set_ylabel(r"Mean $\kappa$ across datasets")
        ax.set_title("E3: DA-SRP / DA-ARF ablation (RQ4)")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    ax = axes[1][0]
    e4 = per_block["E4"].get("summary")
    if e4 is not None and len(e4):
        df = aggregate.add_generator_dynamics(e4)
        means = (df.groupby(["variant", "dynamics"]).kappa_mean.mean()
                 .reset_index())
        for v in [v for v in config.E4_VARIANT_ORDER if v in means.variant.unique()]:
            sub = means[means.variant == v].copy()
            sub["dyn_i"] = sub.dynamics.map({k: i for i, k in enumerate(config.DYNAMICS_ORDER)})
            sub = sub.sort_values("dyn_i")
            ax.plot(sub.dyn_i, sub.kappa_mean, "o-", label=v, linewidth=1.1)
        ax.set_xticks(range(len(config.DYNAMICS_ORDER)))
        ax.set_xticklabels(config.DYNAMICS_ORDER)
        ax.set_ylabel(r"Mean $\kappa$")
        ax.set_title("E4: kappa vs dynamics (RQ1)")
        figures.legend_below(ax, ncol=2)

    ax = axes[1][1]
    e5 = per_block["E5"].get("summary")
    if e5 is not None and len(e5):
        agg = e5.groupby("variant").kappa_mean.mean().sort_values(ascending=False)
        ax.barh(agg.index, agg.values,
                color=sns.color_palette(config.PALETTE, len(agg)))
        ax.invert_yaxis()
        ax.set_xlabel(r"Mean $\kappa$")
        ax.set_title("E5: detector variants (RQ2)")

    ax = axes[1][2]
    # Only datasets run in E1, E2 and E3; E4/E5 use other streams, so no E4/E5 bars here.
    sums = [e1, e2, e3]
    common = (set.intersection(*(set(s.dataset) for s in sums))
              if all(s is not None and len(s) for s in sums) else set())
    rows = []
    if common:
        sel = [s[s.dataset.isin(common)] for s in sums]
        for v in ["HT", "ARF", "SRP", "HT+S1", "ARF+S1", "SRP+S1"]:
            rows.append({"label": f"E1-{v}", "kappa": sel[0][sel[0].variant == v].kappa_mean.mean()})
        rows.append({"label": "E2-best", "kappa": sel[1].groupby("dataset").kappa_mean.max().mean()})
        for v in ["DA-SRP-A", "DA-SRP-ABC"]:
            rows.append({"label": f"E3-{v}", "kappa": sel[2][sel[2].variant == v].kappa_mean.mean()})
    if rows:
        s = pd.DataFrame(rows).dropna()
        ax.bar(s.label, s.kappa,
               color=sns.color_palette(config.PALETTE, len(s)))
        ax.set_ylabel(r"Mean $\kappa$")
        ax.set_title(f"Summary on the {len(common)} datasets common to E1-E3")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    fig.suptitle("Research questions summary", fontsize=14)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.12,
                        hspace=0.95, wspace=0.35)
    figures.save_fig(fig, "cross_rq_summary")


def run():
    print("\n[Cross] Cross-experiment synthesis")
    per_block = {block: loaders.load_block(block) for block in config.BLOCKS}
    master = loaders.load_master_summary()
    df = dedupe_runs(_ensure_master(master, per_block))
    table_best_methods(df, per_block["E1"].get("summary"))
    e1 = per_block["E1"].get("summary")
    ref = set(e1.dataset) if e1 is not None and len(e1) else set(df.dataset)
    scope, datasets = common_scope(df, ref)
    table_resource_vs_kappa(scope, datasets)
    plot_pareto(scope, datasets)
    plot_synthetic_vs_real(scope, datasets)
    plot_rq_summary(per_block)

