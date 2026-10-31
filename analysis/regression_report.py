"""E6 regression report: LaTeX table + R^2 bar chart from results_regression/E6_regression.csv.

Run:  analysis/.venv/bin/python analysis/regression_report.py
Outputs:
  stream/results/tables/tab_e6_regression.tex
  stream/results/figures/e6_regression_r2.pdf
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Shared thesis figure style (mirrors analysis/config.py so E6 matches E1--E5 figures).
PALETTE = ["#0173b2", "#de8f05", "#cc78bc", "#029e73", "#d55e00",
           "#fbafe4", "#949494", "#ca9161", "#ece133", "#56b4e9"]
PLOT_RC = {
    "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "legend.title_fontsize": 10,
    "figure.titlesize": 13, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
}

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "stream" / "results_regression" / "E6_regression.csv"
TABLES = ROOT / "stream" / "results" / "tables"
FIGURES = ROOT / "stream" / "results" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DATASET_ORDER = ["HyperplaneReg-Low", "HyperplaneReg-High", "YahooFinance", "NYCTaxi"]
VARIANT_ORDER = ["MeanBaseline", "FIMTDD", "ARF-Reg", "SRP-Reg", "ARF-Reg+S1"]


def fmt(mean, std):
    return f"{mean:.3f} $\\pm$ {std:.3f}"


def main():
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

    # ---------- LaTeX table ----------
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
    (TABLES / "tab_e6_regression.tex").write_text("\n".join(lines))
    print(f"[ok] wrote {TABLES/'tab_e6_regression.tex'}")

    # ---------- R^2 bar chart ----------
    sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=1.05)
    plt.rcParams.update(PLOT_RC)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    variants = [v for v in VARIANT_ORDER if v in set(agg["variant"])]
    x = range(len(datasets))
    w = 0.8 / max(1, len(variants))
    colors = {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(VARIANT_ORDER)}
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
    fig.savefig(FIGURES / "e6_regression_r2.pdf", bbox_inches="tight")
    print(f"[ok] wrote {FIGURES/'e6_regression_r2.pdf'}")


if __name__ == "__main__":
    main()
