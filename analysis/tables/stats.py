"""Tables and CD diagrams from the pre-computed stat_tests/ outputs."""
from __future__ import annotations

import shutil

import pandas as pd

from .. import config
from ..common import latex


def write_stat_tables(block: str, stat_tests: dict, posthoc_metrics=("kappa",)):
    """All-pairs Nemenyi/Wilcoxon tables (appendix material) and CD diagrams from the runner.

    Friedman and average ranks come from tables.hypothesis (computed inside model families), and
    the planned tests from tables.hypothesis.run_family; the runner's whole-block Friedman and rank
    files are not used for the thesis.
    """
    for metric in posthoc_metrics:
        nemenyi_table(block, stat_tests, metric)
        wilcoxon_table(block, stat_tests, metric)
    export_cd_diagrams(block, stat_tests)


def friedman_table(block: str, stat_tests: dict):
    if not stat_tests:
        return
    f = stat_tests.get("friedman")
    if f is None or f.empty:
        return
    cols = [c for c in ["metric", "num_algorithms", "num_datasets",
                        "statistic", "p_value", "significant"] if c in f.columns]
    df = f[cols].copy()
    df["statistic"] = df["statistic"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "-")
    df["p_value"] = df["p_value"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "-")
    df = df.set_index("metric")
    body = latex.df_to_booktabs(df, ndigits=4, index_name="Metric")
    latex.write_table(
        f"tab_{block.lower()}_friedman", body,
        caption=f"{block} Friedman omnibus across variants (per metric).",
        label=f"tab:{block.lower()}_friedman",
    )


def rank_table(block: str, stat_tests: dict, metric: str):
    per = stat_tests.get("per_metric", {}).get(metric, {})
    df = per.get("avg_ranks")
    if df is None or df.empty:
        return
    df = df.sort_values("avg_rank").set_index("method")
    body = latex.df_to_booktabs(df, ndigits=3, index_name="Method")
    latex.write_table(
        f"tab_{block.lower()}_avg_ranks_{metric}", body,
        caption=f"{block} average ranks on {metric}.",
        label=f"tab:{block.lower()}_avg_ranks_{metric}",
    )


def wilcoxon_table(block: str, stat_tests: dict, metric: str):
    w = stat_tests.get("wilcoxon")
    if w is None or w.empty:
        return
    sub = w[w.metric == metric].copy() if "metric" in w.columns else w.copy()
    if sub.empty:
        return
    cols = [c for c in ["variant_a", "variant_b", "n", "statistic",
                        "p_value", "p_adjusted", "significant", "effect_size"]
            if c in sub.columns]
    sub = sub[cols].reset_index(drop=True)
    for c in ["statistic", "p_value", "p_adjusted", "effect_size"]:
        if c in sub.columns:
            sub[c] = sub[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "-")
    sub.index = range(1, len(sub) + 1)
    body = latex.df_to_booktabs(sub, ndigits=4, index_name="#")
    latex.write_table(
        f"tab_{block.lower()}_wilcoxon_{metric}", body,
        caption=f"{block} Wilcoxon signed-rank pairs on {metric} (with Holm-adjusted p-values).",
        label=f"tab:{block.lower()}_wilcoxon_{metric}",
    )


def nemenyi_table(block: str, stat_tests: dict, metric: str):
    n = stat_tests.get("nemenyi")
    if n is None or n.empty:
        return
    sub = n[n.metric == metric].copy() if "metric" in n.columns else n.copy()
    if sub.empty:
        return
    cols = [c for c in ["variant_a", "variant_b", "rank_diff",
                        "critical_difference", "significant"]
            if c in sub.columns]
    sub = sub[cols].reset_index(drop=True)
    sub.index = range(1, len(sub) + 1)
    body = latex.df_to_booktabs(sub, ndigits=4, index_name="#")
    latex.write_table(
        f"tab_{block.lower()}_nemenyi_{metric}", body,
        caption=f"{block} Nemenyi post-hoc on {metric}.",
        label=f"tab:{block.lower()}_nemenyi_{metric}",
    )


def export_cd_diagrams(block: str, stat_tests: dict):
    """Copy the runner's CD diagram SVGs to figures/<block>_stat_tests/."""
    if not stat_tests:
        return
    out = config.FIGURES_DIR / f"{block.lower()}_stat_tests"
    out.mkdir(parents=True, exist_ok=True)
    for metric, files in stat_tests.get("per_metric", {}).items():
        if metric not in config.CD_DIAGRAM_METRICS:
            continue
        svg = files.get("cd_diagram_svg")
        if svg and svg.exists():
            dest = out / f"{block.lower()}_cd_{metric}.svg"
            shutil.copyfile(svg, dest)
            print(f"  [fig] {dest.relative_to(config.OUTPUT_DIR)}")
