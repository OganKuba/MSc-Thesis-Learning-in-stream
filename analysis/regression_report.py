"""E6 regression: LaTeX table and R^2 bar chart."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from . import config, plot_utils

CSV = config.REGRESSION_DIR / "E6_regression.csv"

DATASET_ORDER = ["HyperplaneReg-Low", "HyperplaneReg-High", "YahooFinance", "NYCTaxi"]
VARIANT_ORDER = ["MeanBaseline", "FIMTDD", "ARF-Reg", "SRP-Reg", "ARF-Reg+S1"]


def fmt(mean, std):
    return f"{mean:.3f} $\\pm$ {std:.3f}"


def run():
    print("\n[E6] Regression")
    if not CSV.exists():
        print(f"  E6 results missing ({CSV}), skipping")
        return
    df = pd.read_csv(CSV)
    df = df[df["status"] == "OK"].copy()
    g = df.groupby(["dataset", "variant"])
    agg = g.agg(
        rmse_m=("rmse", "mean"), rmse_s=("rmse", "std"),
        mae_m=("mae", "mean"), mae_s=("mae", "std"),
        r2_m=("r2", "mean"), r2_s=("r2", "std"),
        r2c_m=("r2_cumulative", "mean"),
        sel_m=("sel_count", "mean"),
    ).fillna(0.0).reset_index()

    lines = [
        r"\begin{table}[ht]", r"\centering",
        r"\caption{E6 regression: final-window RMSE, MAE and $R^2$ (mean $\pm$ std over five seeds) "
        r"and mean selected-feature count. Lower RMSE/MAE and higher $R^2$ are better; "
        r"$R^2\le 0$ means no improvement over the running-mean baseline. Metrics are the last "
        r"1{,}000-instance window, consistent with E1--E5; on the deterministic real streams the "
        r"tree/forest regressors carry no seed, so their std is zero.}",
        r"\label{tab:e6_regression}",
        r"\begin{tabular}{llcccc}", r"\toprule",
        r"dataset & variant & RMSE & MAE & $R^2$ & sel \\", r"\midrule",
    ]
    datasets = [d for d in DATASET_ORDER if d in set(agg["dataset"])]
    for di, ds in enumerate(datasets):
        sub = agg[agg["dataset"] == ds]
        variants = [v for v in VARIANT_ORDER if v in set(sub["variant"])]
        for vi, v in enumerate(variants):
            row = sub[sub["variant"] == v].iloc[0]
            dcell = ds if vi == 0 else ""
            lines.append(
                f"{dcell} & {v} & {fmt(row.rmse_m,row.rmse_s)} & {fmt(row.mae_m,row.mae_s)} & "
                f"{fmt(row.r2_m,row.r2_s)} & {row.sel_m:.1f} \\\\"
            )
        if di < len(datasets) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (config.TABLES_DIR / "tab_e6_regression.tex").write_text("\n".join(lines))
    print("  [tab] tables/tab_e6_regression.tex")

    plot_utils.setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    variants = [v for v in VARIANT_ORDER if v in set(agg["variant"])]
    x = range(len(datasets))
    w = 0.8 / max(1, len(variants))
    colors = {v: config.PALETTE[i % len(config.PALETTE)] for i, v in enumerate(VARIANT_ORDER)}
    for k, v in enumerate(variants):
        vals = []
        for ds in datasets:
            r = agg[(agg["dataset"] == ds) & (agg["variant"] == v)]
            vals.append(float(r["r2_m"].iloc[0]) if len(r) else 0.0)
        ax.bar([xi + k * w for xi in x], vals, width=w, label=v,
               color=colors.get(v, None), edgecolor="black", linewidth=0.4)
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_xticks([xi + w * (len(variants) - 1) / 2 for xi in x])
    ax.set_xticklabels(datasets, rotation=15, ha="right")
    ax.set_ylabel(r"final-window $R^2$")
    ax.set_ylim(bottom=min(-0.05, float(agg["r2_m"].min()) - 0.05), top=1.0)
    ax.legend(ncol=len(variants), fontsize=8, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    plot_utils.save_fig(fig, "e6_regression_r2")


if __name__ == "__main__":
    run()
