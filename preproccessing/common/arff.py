import os

import numpy as np
import pandas as pd

MISSING = "?"


def dataframe_to_arff(df: pd.DataFrame, relation: str, target_col: str, path) -> None:
    """Write a classification ARFF; object/bool/category columns and the target become NOMINAL."""
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found in DataFrame columns.")

    cols = [c for c in df.columns if c != target_col] + [target_col]
    df = df[cols]
    nominal = {
        col: sorted(str(v) for v in df[col].dropna().unique())
        for col in cols
        if col == target_col or _is_nominal(df[col])
    }

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"@RELATION {relation}\n\n")
        for col in cols:
            arff_type = "{" + ",".join(nominal[col]) + "}" if col in nominal else "NUMERIC"
            fh.write(f"@ATTRIBUTE {_quote_if_needed(col)} {arff_type}\n")

        fh.write("\n@DATA\n")
        for row in df.itertuples(index=False, name=None):
            fh.write(",".join(_format_value(v, c in nominal) for v, c in zip(row, cols)) + "\n")
    print(f"ARFF written: {path} ({len(df)} rows x {len(cols)} attrs)")


def write_numeric_arff(df: pd.DataFrame, target: str, relation: str, path) -> None:
    """Write a regression ARFF: all attributes NUMERIC, rows with NaN dropped, floats as repr()."""
    feature_cols = [c for c in df.columns if c != target]
    cols = feature_cols + [target]
    df = df.dropna(subset=cols).reset_index(drop=True)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"@RELATION {relation}\n\n")
        for col in feature_cols:
            f.write(f"@ATTRIBUTE {col} NUMERIC\n")
        f.write(f"@ATTRIBUTE {target} NUMERIC\n\n@DATA\n")
        for row in df[cols].to_numpy(dtype=float):
            f.write(",".join(repr(float(x)) for x in row) + "\n")
    print(f"ARFF written: {path} ({len(df)} rows, {len(feature_cols)} features)")


def _is_nominal(series: pd.Series) -> bool:
    return (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or hasattr(series, "cat")
    )


def _quote_if_needed(name: str) -> str:
    if any(ch in name for ch in (" ", ",", "'", "%", "\\", "{", "}", "@")):
        return "'" + name.replace("'", "\\'") + "'"
    return name


def _format_value(val, nominal: bool) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return MISSING
    if nominal:
        # Integral floats in nominal columns are written without the decimal point.
        if isinstance(val, (float, np.floating)) and not np.isnan(val):
            return str(int(val))
        return str(val)
    if isinstance(val, (bool, np.bool_)):
        return "1" if val else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{val:.10g}"
