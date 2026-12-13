import os

import numpy as np
import pandas as pd

MISSING = "?"
_SPECIAL_CHARS = (" ", ",", "'", "%", "\\", "{", "}", "@")


def dataframe_to_arff(df: pd.DataFrame, relation: str, target_col: str, path) -> None:
    """Write a classification ARFF; string/bool/category columns and the target become NOMINAL."""
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found in DataFrame columns.")

    cols = [c for c in df.columns if c != target_col] + [target_col]
    df = df[cols]
    nominal = {
        col: sorted({_nominal_str(v) for v in df[col] if not _is_missing(v)})
        for col in cols
        if col == target_col or _is_nominal(df[col])
    }

    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"@RELATION {relation}\n\n")
        for col in cols:
            if col in nominal:
                arff_type = "{" + ",".join(_quote(v) for v in nominal[col]) + "}"
            else:
                arff_type = "NUMERIC"
            fh.write(f"@ATTRIBUTE {_quote(col)} {arff_type}\n")

        fh.write("\n@DATA\n")
        for row in df.itertuples(index=False, name=None):
            fh.write(",".join(_format_value(v, c in nominal) for v, c in zip(row, cols)) + "\n")
    print(f"ARFF written: {path} ({len(df)} rows x {len(cols)} attrs)")


def write_numeric_arff(df: pd.DataFrame, target: str, relation: str, path) -> None:
    """Write a regression ARFF: all attributes NUMERIC, rows with NaN dropped, floats as repr()."""
    feature_cols = [c for c in df.columns if c != target]
    cols = feature_cols + [target]
    df = df.dropna(subset=cols).reset_index(drop=True)

    _ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"@RELATION {relation}\n\n")
        for col in feature_cols:
            f.write(f"@ATTRIBUTE {_quote(col)} NUMERIC\n")
        f.write(f"@ATTRIBUTE {_quote(target)} NUMERIC\n\n@DATA\n")
        for row in df[cols].to_numpy(dtype=float):
            f.write(",".join(repr(float(x)) for x in row) + "\n")
    print(f"ARFF written: {path} ({len(df)} rows, {len(feature_cols)} features)")


def _ensure_parent_dir(path) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _is_nominal(series: pd.Series) -> bool:
    return (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def _is_missing(val) -> bool:
    # Covers None, float/np.float32 NaN, pd.NA and NaT.
    return val is None or (pd.api.types.is_scalar(val) and bool(pd.isna(val)))


def _quote(text: str) -> str:
    """Quote an ARFF name or nominal value when it contains special characters."""
    text = str(text)
    if any(ch in text for ch in _SPECIAL_CHARS):
        return "'" + text.replace("'", "\\'") + "'"
    return text


def _nominal_str(val) -> str:
    """Nominal label; integral floats drop the decimal point (1.0 -> '1'). Used for header and data alike."""
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val)


def _format_value(val, nominal: bool) -> str:
    if _is_missing(val):
        return MISSING
    if nominal:
        return _quote(_nominal_str(val))
    if isinstance(val, (bool, np.bool_)):
        return "1" if val else "0"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{val:.10g}"
