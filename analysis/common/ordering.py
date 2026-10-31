"""Thesis ordering of datasets/variants and summary pivots."""
from __future__ import annotations

import pandas as pd

from .. import config


def ordered_datasets(df, col="dataset"):
    if df is None or col not in df.columns:
        return []
    present = [d for d in config.DATASET_ORDER if d in df[col].unique()]
    extras = [d for d in df[col].unique() if d not in present]
    return present + extras


def ordered_variants(block: str, df, col="variant"):
    if df is None or col not in df.columns:
        return []
    order = config.VARIANT_ORDER_BY_BLOCK.get(block, [])
    present = [v for v in order if v in df[col].unique()]
    extras = [v for v in df[col].unique() if v not in present]
    return present + extras


def per_dataset_targets(block: str, df, col="dataset"):
    """Datasets that get per-dataset figures in this block."""
    present = ordered_datasets(df, col=col)
    wanted = config.PER_DATASET_FIGURES.get(block)
    if wanted is None:
        return present
    return [d for d in present if d in wanted]


def pick_seed(df):
    """Smallest seed present, or None."""
    if df is None or "seed" not in df.columns or df.empty:
        return None
    return sorted(df.seed.unique())[0]


def drop_saturated(block: str, df: pd.DataFrame, metric_col: str,
                   dataset_col: str = "dataset") -> pd.DataFrame:
    """Drop datasets where this metric saturates in this block."""
    if df is None or dataset_col not in df.columns:
        return df
    if metric_col not in config.SATURATED_METRICS:
        return df
    drop = config.SATURATED_DATASETS_BY_BLOCK.get(block, set())
    if not drop:
        return df
    return df[~df[dataset_col].isin(drop)]


def metric_pivot(block: str, summary: pd.DataFrame, metric_col: str,
                 index="dataset", columns="variant") -> pd.DataFrame:
    """Mean of `metric_col` pivoted to index x columns in thesis order."""
    summary = drop_saturated(block, summary, metric_col)
    rows = ordered_datasets(summary, index) if index == "dataset" else ordered_variants(block, summary, index)
    cols = ordered_variants(block, summary, columns) if columns == "variant" else ordered_datasets(summary, columns)
    pv = summary.pivot_table(index=index, columns=columns, values=metric_col, aggfunc="mean")
    pv = pv.reindex([r for r in rows if r in pv.index])
    return pv.reindex(columns=[c for c in cols if c in pv.columns])
