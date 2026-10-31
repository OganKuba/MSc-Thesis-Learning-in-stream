"""Generate tab_e1_mean_windowed_kappa: E1 standard Cohen's kappa averaged over all evaluation
windows (per seed averaged over the run, then mean +/- std across seeds), for the four streams
shown in the E1 timeseries figures. Computed from E1/windows.csv (no such column in master_summary).
"""
from __future__ import annotations

import pandas as pd

from . import config, latex_tables

# The four streams shown in the E1 timeseries figures, and the E1 variant column order.
DATASETS = ["SEA", "Hyperplane", "YahooFinance", "NHTS"]
VARIANTS = ["HT", "ARF", "SRP", "HT+S1", "ARF+S1", "SRP+S1", "Majority", "NoChange"]


def _cell(mean: float, std: float, best: bool) -> str:
    s = f"{mean:.3f}\\pm{std:.3f}"
    return f"$\\mathbf{{{s}}}$" if best else f"${s}$"


def run():
    path = config.E1_DIR / "windows.csv"
    if not path.exists():
        print(f"  [mean-windowed-kappa] missing {path}, skipping")
        return
    df = pd.read_csv(path)
    # per (dataset, variant, seed): mean windowed kappa over the run; then mean/std across seeds.
    per_seed = df.groupby(["dataset", "variant", "seed"])["kappa"].mean().reset_index()
    agg = per_seed.groupby(["dataset", "variant"])["kappa"].agg(["mean", "std"]).reset_index()
    agg["std"] = agg["std"].fillna(0.0)
    lut = {(r.dataset, r.variant): (r["mean"], r["std"]) for _, r in agg.iterrows()}

    cols = [v for v in VARIANTS if any((d, v) in lut for d in DATASETS)]
    if not cols:
        print("  [mean-windowed-kappa] no matching variants, skipping")
        return

    header = "Dataset & " + " & ".join(cols) + " \\\\"
    rows = []
    for d in DATASETS:
        vals = {v: lut.get((d, v)) for v in cols}
        present = {v: mv for v, mv in vals.items() if mv is not None}
        if not present:
            continue
        best_v = max(present, key=lambda v: present[v][0])
        cells = [
            (_cell(vals[v][0], vals[v][1], v == best_v) if vals[v] is not None else "--")
            for v in cols
        ]
        rows.append(f"{d} & " + " & ".join(cells) + " \\\\")

    colspec = "l" + "c" * len(cols)
    body = (
        "\\scriptsize\n"
        "\\begin{adjustbox}{max width=\\textwidth}\n"
        f"\\begin{{tabular}}{{{colspec}}}\n"
        "\\toprule\n"
        f"{header}\n"
        "\\midrule\n"
        + "\n".join(rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{adjustbox}"
    )
    caption = (
        "E1 standard Cohen's $\\kappa$ averaged over all evaluation windows for the four streams "
        "shown in Figures~\\ref{fig:e1-timeseries-synthetic} and~\\ref{fig:e1-timeseries-real}. "
        "For each seed, windowed $\\kappa$ is first averaged over the run, cells report the mean "
        "$\\pm$ one standard deviation of these five run-level means. Bold = best mean per row."
    )
    latex_tables.write_table(
        "tab_e1_mean_windowed_kappa", body,
        caption=caption, label="tab:e1_mean_windowed_kappa", position="htbp",
    )


if __name__ == "__main__":
    run()
