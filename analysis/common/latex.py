"""LaTeX booktabs table formatting and writing."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .. import config

# Metric tables with at most this many value columns show mean ± std over the seeds.
STD_MAX_COLUMNS = 8

# Caption fragments of the metric tables: what a run's value is and how the seeds are aggregated.
WINDOWED = r"mean over each run's full, non-overlapping 1{,}000-instance windows"
SEEDS_STD = r"mean $\pm$ standard deviation over the five seeds"
SEEDS_MEAN = r"mean over the five seeds (standard deviations omitted for width)"
# The same as one caption sentence. The first caption sentence stays a short title, because
# the thesis takes it as the List of Tables entry.
AGG_STD = (r"Each run contributes the mean over its full, non-overlapping 1{,}000-instance "
           r"windows, shown as mean $\pm$ standard deviation over the five seeds.")
AGG_MEAN = (r"Each run contributes the mean over its full, non-overlapping 1{,}000-instance "
            r"windows, shown as the mean over the five seeds (standard deviations omitted for "
            r"width).")

# Greek letters allowed in column names, written in math mode.
_GREEK = [("ΔκT", r"$\Delta\kappa_T$"), ("Δκ", r"$\Delta\kappa$"), ("κT", r"$\kappa_T$"),
          ("κ", r"$\kappa$"), ("Δ", r"$\Delta$"), ("χ²", r"$\chi^2$")]


def escape(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s)
    return (s.replace("\\", r"\textbackslash{}")
             .replace("&", r"\&")
             .replace("%", r"\%")
             .replace("#", r"\#")
             .replace("_", r"\_"))


def tex_text(s) -> str:
    """escape() plus the Greek letters of column names (κ, Δ, χ²) in math mode."""
    s = escape(s)
    for plain, tex in _GREEK:
        s = s.replace(plain, tex)
    return s


def fmt_num(x, ndigits=3, dash="-"):
    if x is None:
        return dash
    try:
        if isinstance(x, str):
            return escape(x)
        if np.isnan(x):
            return dash
        if isinstance(x, (int, np.integer)):
            return str(int(x))
        return f"{x:.{ndigits}f}"
    except Exception:
        return escape(x)


def bold(s):
    return r"\textbf{" + s + "}"


def df_to_booktabs(df: pd.DataFrame, ndigits=3, bold_max_per_row=False, index_name=None,
                   bold_max_per_col=False, std: pd.DataFrame | None = None) -> str:
    """Booktabs tabular; optionally bold the max of each row or each column.

    std: a frame with df's index and columns; each cell then reads "mean ± std".
    """
    df = df.copy()
    if index_name is not None:
        df.index.name = index_name
    if bold_max_per_row and bold_max_per_col:
        raise ValueError("bold_max_per_row and bold_max_per_col are mutually exclusive")
    cols = list(df.columns)
    col_max = {}
    if bold_max_per_col:
        for c in cols:
            vals = pd.to_numeric(df[c], errors="coerce")
            col_max[c] = None if vals.isna().all() else vals.idxmax()
    align = "l" + "c" * len(cols)
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    head = df.index.name or ""
    header_cells = [tex_text(head[:1].upper() + head[1:])] + [tex_text(c) for c in cols]
    lines.append(" & ".join(header_cells) + " \\\\")
    lines.append("\\midrule")
    for idx, row in df.iterrows():
        cells = [escape(idx)]
        max_idx = _row_argmax(row) if bold_max_per_row else -1
        for j, v in enumerate(row):
            cell = fmt_num(v, ndigits=ndigits)
            if j == max_idx and bold_max_per_row:
                cell = bold(cell)
            elif bold_max_per_col and col_max.get(cols[j]) == idx:
                cell = bold(cell)
            if std is not None and pd.notna(v) and pd.notna(std.at[idx, cols[j]]):
                cell += r" $\pm$ " + fmt_num(std.at[idx, cols[j]], ndigits=ndigits)
            cells.append(cell)
        lines.append(" & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def _row_argmax(row) -> int:
    """Position of the largest numeric value in a row, -1 if none."""
    numeric_vals = []
    for v in row:
        try:
            numeric_vals.append(float(v))
        except Exception:
            numeric_vals.append(np.nan)
    arr = np.array(numeric_vals, dtype=float)
    if np.all(np.isnan(arr)):
        return -1
    return int(np.nanargmax(arr))


def _fit_wide_tabular(body: str) -> str:
    """Wrap the tabular in \\adjustbox{max width=\\textwidth}: a table wider than the text shrinks
    to fit, a narrower one keeps its size."""
    m = re.search(r"\\begin\{tabular\}\{([lcr]+)\}", body)
    if m is None:
        return body
    body = body.replace(m.group(0), "\\adjustbox{max width=\\textwidth}{%\n" + m.group(0), 1)
    return body.replace("\\end{tabular}", "\\end{tabular}%\n}", 1)


def write_table(name: str, body: str, caption: str, label: str, position: str = "ht"):
    body = _fit_wide_tabular(body)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / f"{name}.tex"
    full = (
        f"\\begin{{table}}[{position}]\n"
        f"\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"{body}\n"
        f"\\end{{table}}\n"
    )
    path.write_text(full)
    print(f"  [tab] {path.relative_to(config.OUTPUT_DIR)}")


def write_df_table(name: str, df: pd.DataFrame, caption: str, label: str,
                   ndigits: int = 3, bold_max_per_row: bool = True,
                   bold_max_per_col: bool = False, std: pd.DataFrame | None = None):
    """Write a pivot/data frame as a booktabs table (std: "mean ± std" cells); skip if empty."""
    if df is None or df.empty:
        return
    if std is not None:
        std = std.reindex(index=df.index, columns=df.columns)
    body = df_to_booktabs(
        df, ndigits=ndigits, bold_max_per_row=bold_max_per_row,
        bold_max_per_col=bold_max_per_col,
        index_name=df.index.name or "", std=std,
    )
    write_table(name, body, caption=caption, label=label)
