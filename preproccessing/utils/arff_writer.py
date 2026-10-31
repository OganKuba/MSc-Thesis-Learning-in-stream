import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def dataframe_to_arff(
    df: pd.DataFrame,
    relation_name: str,
    target_col: str,
    output_path: str,
    missing_value: str = "?",
) -> None:
    if target_col not in df.columns:
        raise ValueError(
            f"target_col '{target_col}' not found in DataFrame columns."
        )

    _ensure_parent_dir(output_path)
    ordered_cols = _ordered_columns(df, target_col)
    df = df[ordered_cols]
    nominal_cols = _nominal_columns(df, ordered_cols, target_col)

    logger.info(
        "Writing ARFF: %s  (%d rows × %d attrs, target=%s)",
        output_path, len(df), len(ordered_cols), target_col,
    )
    _write_arff_core(
        df=df,
        path=output_path,
        relation=relation_name,
        cols=ordered_cols,
        nominal_cols=nominal_cols,
        missing_value=missing_value,
    )
    logger.info("ARFF written → %s", output_path)


def write_arff(
    df: pd.DataFrame,
    path: str,
    relation: str,
    nominal_cols: Optional[dict[str, list[str]]] = None,
    class_col: Optional[str] = None,
    missing_value: str = "?",
) -> None:
    if nominal_cols is None:
        nominal_cols = {}

    if class_col is not None and class_col not in df.columns:
        raise ValueError(f"class_col '{class_col}' not found in DataFrame columns.")

    _ensure_parent_dir(path)

    cols = _ordered_columns(df, class_col)
    df = df[cols]

    logger.info("Writing ARFF: %s  (%d rows × %d attrs)", path, len(df), len(cols))
    _write_arff_core(
        df=df,
        path=path,
        relation=relation,
        cols=cols,
        nominal_cols=nominal_cols,
        missing_value=missing_value,
    )
    logger.info("ARFF written successfully → %s", path)


def _ensure_parent_dir(path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def _ordered_columns(df: pd.DataFrame, last_col: Optional[str]) -> list[str]:
    cols = [c for c in df.columns if c != last_col]
    if last_col is not None:
        cols.append(last_col)
    return cols


def _nominal_columns(
    df: pd.DataFrame,
    ordered_cols: list[str],
    target_col: str,
) -> dict[str, list[str]]:
    nominal_cols: dict[str, list[str]] = {}
    for col in ordered_cols:
        series = df[col]
        if col == target_col or _should_be_nominal(series):
            nominal_cols[col] = sorted(str(v) for v in series.dropna().unique())
    return nominal_cols


def _should_be_nominal(series: pd.Series) -> bool:
    """Return True when the series should be written as a NOMINAL."""
    if pd.api.types.is_bool_dtype(series):
        return True
    if pd.api.types.is_object_dtype(series):
        return True
    if hasattr(series, "cat"):  # CategoricalDtype
        return True
    return False


def _infer_arff_type(series: pd.Series) -> str:
    """Return the ARFF type string for a pandas Series."""
    if _should_be_nominal(series):
        return "STRING"
    return "NUMERIC"


def _write_arff_core(
    df: pd.DataFrame,
    path: str,
    relation: str,
    cols: list[str],
    nominal_cols: dict[str, list[str]],
    missing_value: str,
) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"@RELATION {relation}\n\n")

        for col in cols:
            safe_name = _quote_if_needed(col)
            arff_type = _attribute_type(df[col], nominal_cols.get(col))
            fh.write(f"@ATTRIBUTE {safe_name} {arff_type}\n")

        fh.write("\n@DATA\n")
        for row in df.itertuples(index=False, name=None):
            parts = [
                _format_value(val, col, nominal_cols, missing_value)
                for val, col in zip(row, cols)
            ]
            fh.write(",".join(parts) + "\n")


def _attribute_type(series: pd.Series, nominal_values: Optional[list[str]]) -> str:
    if nominal_values is None:
        return _infer_arff_type(series)

    values = ",".join(str(v) for v in nominal_values)
    return f"{{{values}}}"


def _quote_if_needed(name: str) -> str:
    """Wrap attribute name in single quotes if it contains special."""
    if any(ch in name for ch in (" ", ",", "'", "%", "\\", "{", "}", "@")):
        escaped = name.replace("'", "\\'")
        return f"'{escaped}'"
    return name


def _format_value(
    val,
    col: str,
    nominal_cols: dict[str, list[str]],
    missing_value: str,
) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return missing_value

    if col in nominal_cols:
        if isinstance(val, (float, np.floating)) and not np.isnan(val):
            return str(int(val))
        return str(val)

    if isinstance(val, (bool, np.bool_)):
        return "1" if val else "0"

    if isinstance(val, (int, np.integer)):
        return str(int(val))

    if isinstance(val, (float, np.floating)):
        return f"{val:.10g}"

    s = str(val)
    if "," in s or "'" in s or '"' in s or "\n" in s:
        s = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{s}"'
    return s
