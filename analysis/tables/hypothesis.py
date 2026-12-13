"""Planned hypothesis tests per block: paired Wilcoxon, Holm within the family, rank-biserial r.

Each block declares a family of planned comparisons (thesis, Section 3.14.4). A test pairs variant A
with variant B on paired observations (one per synthetic dataset and seed, one per real dataset; see
``_pair``), optionally on a subset of datasets. Holm is applied within the family, separately per
metric, over the tests marked ``holm=True``; the others are descriptive. Per-dataset win/tie/loss
counts complement the p-values: with few datasets the p-values do not generalise across problems.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from .. import config, loaders
from ..common import aggregate, latex

# Lower is better for these metrics; everything else is higher-is-better.
LOWER_IS_BETTER = {"recovery_max_drop", "detection_delay"}
METRIC_TEX = {
    "kappa": r"$\kappa$",
    "kappa_temporal": r"$\kappa_T$",
    "recovery_max_drop": "max drop",
    "detection_delay": "delay",
}
# Differences smaller than this count as ties in W/T/L.
TIE_EPS = 1e-9


@dataclass(frozen=True)
class Test:
    """One planned comparison: A vs B on the given datasets (None = all datasets of the block)."""
    hypothesis: str
    a: str
    b: str
    datasets: tuple[str, ...] | None = None
    data_label: str = ""
    holm: bool = True


def _runs_raw() -> pd.DataFrame | None:
    return loaders._safe_read(config.RESULTS_DIR / "runs_raw.csv")


def per_run_metrics(block: str, data: dict) -> pd.DataFrame:
    """One row per (dataset, variant, seed) with kappa, kappa_temporal and recovery_max_drop.

    kappa (mean windowed kappa over the run's full windows) comes from runs_raw.csv;
    kappa_temporal is the mean windowed temporal kappa over the same windows and
    recovery_max_drop the mean max accuracy drop over the stream's known drifts (NaN for streams
    without known drift points), the same
    definitions the runner uses for its summaries.
    """
    keys = ["dataset", "variant", "seed"]
    raw = _runs_raw()
    if raw is None:
        return pd.DataFrame(columns=keys)
    raw = raw[(raw.block == block) & (raw.status == "OK")]
    out = raw[keys + ["kappa"]].copy()
    # Datasets where kappa saturates are left out of the kappa tests, as out of the kappa tables.
    saturated = config.SATURATED_DATASETS_BY_BLOCK.get(block, set())
    out.loc[out.dataset.isin(saturated), "kappa"] = np.nan
    windows = data.get("windows")
    if windows is not None and "kappa_temporal" in windows.columns:
        kt = aggregate.full_windows(windows).groupby(keys, as_index=False).kappa_temporal.mean()
        out = out.merge(kt, on=keys, how="left")
    recovery = data.get("recovery_time")
    if recovery is not None and "max_drop" in recovery.columns:
        rd = (recovery.groupby(keys, as_index=False).max_drop.mean()
              .rename(columns={"max_drop": "recovery_max_drop"}))
        out = out.merge(rd, on=keys, how="left")
    return out


def rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial r = (T+ - T-) / (T+ + T-) on the non-zero differences."""
    d = d[np.isfinite(d) & (np.abs(d) > 0)]
    if len(d) == 0:
        return np.nan
    ranks = sps.rankdata(np.abs(d))
    t_plus, t_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((t_plus - t_minus) / (t_plus + t_minus))


def paired_test(a: np.ndarray, b: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank on a - b (zeros dropped), with median and rank-biserial r."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    nonzero = d[np.abs(d) > 0]
    res = {"n": int(len(d)), "median_delta": float(np.median(d)) if len(d) else np.nan,
           "r": rank_biserial(d), "p": np.nan}
    if len(nonzero) >= 1:
        try:
            res["p"] = float(sps.wilcoxon(nonzero, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            pass
    return res


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values; NaN entries stay NaN and are not counted."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan)
    idx = [i for i in np.argsort(p) if np.isfinite(p[i])]
    m, running = len(idx), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def wtl(per_dataset_delta: pd.Series, metric: str) -> str:
    """Win/tie/loss of A over B counted on per-dataset mean differences."""
    d = per_dataset_delta.dropna()
    if metric in LOWER_IS_BETTER:
        d = -d
    w, l = int((d > TIE_EPS).sum()), int((d < -TIE_EPS).sum())
    return f"{w}/{len(d) - w - l}/{l}"


def _pair(per_run: pd.DataFrame, t: Test, metric: str) -> pd.DataFrame:
    """Paired observations of a test: one per (synthetic dataset, seed), one per real dataset.

    On a synthetic stream every seed generates a different stream, so the seeds are independent
    realisations. On a real dataset the stream is the same and the seed only changes the model's
    randomness, so its seeds are averaged into one observation (no pseudo-replication).
    """
    sub = per_run if t.datasets is None else per_run[per_run.dataset.isin(t.datasets)]
    if metric not in sub.columns:
        return pd.DataFrame()
    a = sub[sub.variant == t.a][["dataset", "seed", metric]]
    b = sub[sub.variant == t.b][["dataset", "seed", metric]]
    pairs = a.merge(b, on=["dataset", "seed"], suffixes=("_a", "_b")).dropna()
    real = pairs.dataset.isin(config.REAL_DATASETS)
    if real.any():
        cols = [f"{metric}_a", f"{metric}_b"]
        collapsed = pairs[real].groupby("dataset", as_index=False)[cols].mean()
        collapsed["seed"] = -1
        pairs = pd.concat([pairs[~real], collapsed[pairs.columns]], ignore_index=True)
    return pairs


def run_family(per_run: pd.DataFrame, tests: list[Test], metrics: list[str],
               groups: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """Results of every test x metric, with Holm per metric over the holm=True tests.

    groups: optional named dataset groups (e.g. synthetic / real) that get their own W/T/L column.
    """
    rows = []
    for i, t in enumerate(tests, start=1):
        for metric in metrics:
            pairs = _pair(per_run, t, metric)
            row = {"test": i, "hypothesis": t.hypothesis, "a": t.a, "b": t.b,
                   "data": t.data_label or ("all" if t.datasets is None else ""),
                   "metric": metric, "holm": t.holm}
            if pairs.empty:
                row.update({"n": 0, "median_delta": np.nan, "r": np.nan, "p": np.nan})
                rows.append(row)
                continue
            row.update(paired_test(pairs[f"{metric}_a"].values, pairs[f"{metric}_b"].values))
            row["real"] = bool(pairs.dataset.isin(config.REAL_DATASETS).any())
            per_ds =(pairs.assign(d=pairs[f"{metric}_a"] - pairs[f"{metric}_b"])
                      .groupby("dataset").d.mean())
            row["wtl"] = wtl(per_ds, metric)
            for name, members in (groups or {}).items():
                row[f"wtl_{name}"] = wtl(per_ds[per_ds.index.isin(members)], metric)
            rows.append(row)
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["p_holm"] = np.nan
    for metric in metrics:
        mask = (res.metric == metric) & res.holm
        res.loc[mask, "p_holm"] = holm(res.loc[mask, "p"].tolist())
    return res


def _fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _fmt_d(x, ndigits=3) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x:+.{ndigits}f}"


def write_hypothesis_table(block: str, results: pd.DataFrame, main_metric: str = "kappa",
                           extra_metrics: tuple[str, ...] = (), groups: tuple[str, ...] = (),
                           caption_extra: str = "", name: str | None = None,
                           compact_extra: str | None = None):
    """The block's planned tests: the full results as CSV, every column in <name>_full.tex
    (appendix) and a compact <name>.tex for the main text (one row per test in both).

    Full table, main metric: n, median Delta (A - B), r, p, Holm p, W/T/L per dataset (plus one
    W/T/L column per dataset group). Each extra metric adds its median Delta and Holm p.
    Compact table: A, B (Data if a test is restricted, n if it varies), the main metric's median
    Delta, Holm p and W/T/L, and median Delta and Holm p of each extra metric with Holm-corrected
    tests. compact_extra replaces caption_extra in the compact caption (None = the same text).
    """
    if results is None or results.empty:
        return
    name = name or f"tab_{block.lower()}_hypothesis_tests"
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(config.TABLES_DIR / f"{name}.csv", index=False)

    show_data = results.data.astype(str).str.len().gt(0).any()
    main = results[results.metric == main_metric].set_index("test")
    rows = []
    for test, r in main.iterrows():
        row = {"#": str(test), "Hypothesis": r.hypothesis, "A": r.a, "B": r.b}
        if show_data:
            row["Data"] = r.data
        row.update({
            "n": str(int(r.n)),
            f"med. Δ{latex_metric(main_metric)}": _fmt_d(r.median_delta),
            "r": _fmt_d(r.r, 2),
            "p": _fmt_p(r.p),
            "p Holm": _fmt_p(r.p_holm) if r.holm else "descr.",
            "W/T/L": r.get("wtl", "-"),
        })
        for g in groups:
            row[f"W/T/L {g}"] = r.get(f"wtl_{g}", "-")
        for m in extra_metrics:
            e = results[(results.metric == m) & (results.test == test)]
            if e.empty:
                continue
            e = e.iloc[0]
            row[f"med. Δ{latex_metric(m)}"] = _fmt_d(e.median_delta,
                                                     1 if m == "detection_delay" else 3)
            row[f"p Holm {latex_metric(m).strip()}"] = _fmt_p(e.p_holm) if e.holm else "descr."
        rows.append(row)
    df = pd.DataFrame(rows).set_index("#")
    full_label = f"tab:{name[4:]}_full"
    # Mention real datasets and lower-is-better metrics only when the block has them.
    has_real = "real" in results.columns and results["real"].fillna(False).astype(bool).any()
    lower_full = [METRIC_TEX[m] for m in extra_metrics
                  if m in LOWER_IS_BETTER and not results[results.metric == m].empty]
    method = (f"{block} planned hypothesis tests: full results. The tests use the {block} streams "
              r"(Table~\ref{tab:experiment-blocks}). Two-sided Wilcoxon signed-rank test on paired "
              r"observations (each seed of a synthetic stream, which generates a different stream"
              + (", and the seed mean of each real dataset" if has_real else "")
              + r"), with Holm correction within the block's family, per metric. ")
    terms = (r"med.~$\Delta$ is the median of A$-$B"
             + (f" (lower is better for {' and '.join(lower_full)})" if lower_full else "")
             + r". W/T/L counts datasets where A wins / ties / loses on the dataset mean.")
    caption = (method + r"$n$ is the number of paired observations and $r$ the matched-pairs "
               r"rank-biserial correlation. " + terms + r" The $p$-values refer to these streams "
               r"and are read together with W/T/L."
               + (" " + caption_extra if caption_extra else ""))
    latex.write_table(f"{name}_full", _booktabs_raw(df), caption=caption, label=full_label)

    # Compact table for the main text: corrected p-values and the direction of the effect.
    keep = ["Hypothesis", "A", "B"]
    if "Data" in df.columns and (df["Data"] != "all").any():
        keep.append("Data")
    n_values = df["n"].unique()
    if len(n_values) > 1:
        keep.append("n")
    keep += [f"med. Δ{latex_metric(main_metric)}", "p Holm", "W/T/L"]
    tested = [m for m in extra_metrics if results[results.metric == m].holm.any()]
    for m in tested:
        keep += [f"med. Δ{latex_metric(m)}", f"p Holm {latex_metric(m).strip()}"]
    lower = [METRIC_TEX[m] for m in tested if m in LOWER_IS_BETTER]
    pairs = "one per seed of a synthetic stream" + (", one seed mean per real dataset"
                                                     if has_real else "")
    n_text = (f"$n = {n_values[0]}$ paired observations per test ({pairs})" if len(n_values) == 1
              else rf"$n$ is the number of paired observations ({pairs})")
    extra = caption_extra if compact_extra is None else compact_extra
    caption = (f"{block} planned hypothesis tests. Two-sided Wilcoxon signed-rank test on the "
               f"{block} streams " r"(Table~\ref{tab:experiment-blocks}), Holm "
               r"correction within the block per metric. " + n_text + r". med.~$\Delta$ is the "
               r"median of A$-$B" + (f" (lower is better for {' and '.join(lower)})" if lower else "")
               + r". W/T/L counts datasets where A wins / ties / loses on the dataset mean. Effect "
               rf"sizes $r$ and unadjusted $p$-values are in Table~\ref{{{full_label}}}."
               + (" " + extra if extra else ""))
    latex.write_table(name, _booktabs_raw(df[[c for c in keep if c in df.columns]]),
                      caption=caption, label=f"tab:{name[4:]}")


def latex_metric(metric: str) -> str:
    return {"kappa": "κ", "kappa_temporal": "κT", "recovery_max_drop": " drop",
            "detection_delay": " delay"}.get(metric, " " + metric)


def _booktabs_raw(df: pd.DataFrame) -> str:
    """Booktabs tabular of pre-formatted strings (Greek letters mapped to math mode)."""
    def cell(x):
        s = latex.escape(x).replace("<0.001", "$<$0.001")
        return (s.replace("ΔκT", r"$\Delta\kappa_T$").replace("Δκ", r"$\Delta\kappa$")
                 .replace("κT", r"$\kappa_T$")
                 .replace("κ", r"$\kappa$").replace("Δ", r"$\Delta$")
                 .replace("χ²", r"$\chi^2$"))
    cols = list(df.columns)
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             " & ".join([cell(df.index.name or "")] + [cell(c) for c in cols]) + " \\\\", "\\midrule"]
    for idx, row in df.iterrows():
        lines.append(" & ".join([cell(idx)] + [cell(v) for v in row.values]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


# Friedman and average ranks inside one model family.

def friedman_family(per_run: pd.DataFrame, variants: list[str], metric: str = "kappa") -> dict | None:
    """Friedman chi2 with the Iman-Davenport F on per-dataset means; ranks 1 = best."""
    sub = per_run[per_run.variant.isin(variants)]
    if metric not in sub.columns:
        return None
    means = sub.groupby(["dataset", "variant"])[metric].mean().unstack("variant")
    means = means.reindex(columns=[v for v in variants if v in means.columns]).dropna()
    n, k = means.shape
    if n < 2 or k < 2:
        return None
    signed = -means if metric not in LOWER_IS_BETTER else means
    ranks = signed.rank(axis=1, method="average")
    avg = ranks.mean(axis=0)
    chi2 = 12.0 * n / (k * (k + 1)) * (np.sum(avg.values ** 2) - k * (k + 1) ** 2 / 4.0)
    # Tie correction (as scipy.stats.friedmanchisquare): divide by 1 - sum(t^3 - t) / (n (k^3 - k)).
    ties = sum(float(((c ** 3) - c).sum()) for c in (row.value_counts().values for _, row in signed.iterrows()))
    tie_denom = 1.0 - ties / (n * (k ** 3 - k))
    if tie_denom > 0:
        chi2 /= tie_denom
    denom = n * (k - 1) - chi2
    f = (n - 1) * chi2 / denom if denom > 0 else np.inf
    p = float(sps.f.sf(f, k - 1, (k - 1) * (n - 1))) if np.isfinite(f) else 0.0
    return {"k": k, "N": n, "chi2": float(chi2), "F": float(f), "p": p,
            "avg_ranks": avg.sort_values(), "mean": means.mean(axis=0)}


def write_friedman_tables(block: str, per_run: pd.DataFrame, families: dict[str, list[str]],
                          metric: str = "kappa"):
    """tab_<block>_friedman (one row per family) and tab_<block>_avg_ranks_<metric>."""
    f_rows, r_rows = [], []
    # E1 tests all its variants at once (one family "all"); the other blocks test per family.
    scope = "across all variants" if list(families) == ["all"] else "within each model family"
    for fam, variants in families.items():
        res = friedman_family(per_run, variants, metric)
        if res is None:
            continue
        f_rows.append({"Family": fam, "k": str(res["k"]), "N": str(res["N"]),
                       "χ²": f"{res['chi2']:.3f}", "F": f"{res['F']:.3f}", "p": _fmt_p(res["p"])})
        for v, rk in res["avg_ranks"].items():
            r_rows.append({"Family": fam, "Method": v, "avg rank": f"{rk:.2f}",
                           f"mean {latex_metric(metric).strip()}": f"{res['mean'][v]:.3f}"})
    if f_rows:
        df = pd.DataFrame(f_rows).set_index("Family")
        latex.write_table(
            f"tab_{block.lower()}_friedman", _booktabs_raw(df),
            caption=(f"{block} Friedman test on per-dataset mean {METRIC_TEX.get(metric, metric)} "
                     f"{scope}. " r"$k$ methods, $N$ datasets, Iman--Davenport $F$ "
                     r"with $(k-1, (k-1)(N-1))$ degrees of freedom."),
            label=f"tab:{block.lower()}_friedman")
    if r_rows:
        df = pd.DataFrame(r_rows).set_index("Family")
        latex.write_table(
            f"tab_{block.lower()}_avg_ranks_{metric}", _booktabs_raw(df),
            caption=(f"{block} average ranks on per-dataset mean {METRIC_TEX.get(metric, metric)} "
                     f"{scope} (1 = best)."),
            label=f"tab:{block.lower()}_avg_ranks_{metric}")
