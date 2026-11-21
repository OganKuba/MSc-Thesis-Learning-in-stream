"""Readers for the per-block result CSVs written by the stream runner."""
from __future__ import annotations

from pathlib import Path
import warnings

import pandas as pd

from . import config


def _safe_read(path: Path) -> pd.DataFrame | None:
    """CSV as a data frame, or None (with a warning) if missing or empty."""
    if not path.exists():
        warnings.warn(f"missing file: {path}")
        return None
    try:
        df = pd.read_csv(path, comment="#")
    except pd.errors.EmptyDataError:
        warnings.warn(f"empty file: {path}")
        return None
    if df is None or len(df) == 0:
        warnings.warn(f"no rows: {path}")
        return None
    return df


def parse_pipe(s) -> list[str]:
    if s is None or pd.isna(s) or str(s).strip() == "":
        return []
    return [x.strip() for x in str(s).split("|") if x.strip() != ""]


def parse_pipe_int(s) -> list[int]:
    """Ints from 'a|b|c' (or 'a:x|b:y', keeping the part before ':')."""
    values: list[int] = []
    for x in parse_pipe(s):
        if ":" in x:
            x = x.split(":", 1)[0]
        values.append(int(float(x)))
    return values


_PER_BLOCK_FILES = {
    "windows": "windows.csv",
    "drift_alarms": "drift_alarms.csv",
    "feature_selections": "feature_selections.csv",
    "feature_importance": "feature_importance.csv",
    "recovery_time": "recovery_time.csv",
    "alarm_recovery": "alarm_recovery.csv",
    "adaptation_events": "adaptation_events.csv",
}


def load_block(block: str) -> dict:
    """Summary, per-run CSVs and stat tests of one block."""
    if block not in config.BLOCK_DIRS:
        raise ValueError(f"unknown block: {block}")

    base = config.BLOCK_DIRS[block]
    data = {"summary": _safe_read(base / config.SUMMARY_FILES[block])}
    for key, fname in _PER_BLOCK_FILES.items():
        data[key] = _safe_read(base / fname)
    data["stat_tests"] = load_stat_tests(block)
    return data


def load_master_summary() -> pd.DataFrame | None:
    return _safe_read(config.MASTER_SUMMARY_FILE)


def load_stat_tests(block: str) -> dict:
    """Friedman/Nemenyi/Wilcoxon tables plus per-metric ranks and CD diagram paths."""
    base = config.BLOCK_DIRS[block] / config.STAT_TESTS_SUBDIR
    if not base.exists():
        warnings.warn(f"missing stat_tests dir: {base}")
        return {}
    return {
        "friedman": _safe_read(base / "friedman.csv"),
        "nemenyi": _safe_read(base / "nemenyi.csv"),
        "wilcoxon": _safe_read(base / "wilcoxon.csv"),
        "per_metric": {
            metric: {
                "avg_ranks": _safe_read(base / f"avg_ranks_{metric}.csv"),
                "cd_diagram_svg": base / f"cd_diagram_{metric}.svg",
            }
            for metric in config.STAT_METRICS
        },
    }


def data_inventory():
    """Print which result files each block has."""
    print("=" * 72)
    print("DATA INVENTORY")
    print("=" * 72)

    for name in config.BLOCKS:
        data = load_block(name)
        print(f"\n[{name}]")
        for key, value in data.items():
            if value is None:
                print(f"  {key}: MISSING")
            elif isinstance(value, pd.DataFrame):
                cols_preview = list(value.columns)[:6]
                suffix = "..." if len(value.columns) > 6 else ""
                print(f"  {key}: {len(value)} rows  cols={cols_preview}{suffix}")
            elif isinstance(value, dict):
                stat_keys = [k for k, v in value.items() if v is not None and not isinstance(v, dict)]
                print(f"  {key}: dict ({len(stat_keys)} non-null tables)")
            else:
                print(f"  {key}: {type(value).__name__}")
    master = load_master_summary()
    print()
    print(f"master_summary: {'MISSING' if master is None else f'{len(master)} rows'}")
    print("=" * 72)

