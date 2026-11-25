"""Aggregations of the raw per-run CSVs used by tables and plots."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, loaders

# Adaptation action counters in adaptation_events.csv and their labels.
ACTION_COLS = ["kept_count", "surgical_count", "full_replacement_count",
               "no_replacement_count", "ext_keep_count", "ext_full_count"]
ACTION_LABEL = {
    "kept_count": "KEEP", "surgical_count": "SURGICAL",
    "full_replacement_count": "FULL", "no_replacement_count": "NO_REPL",
    "ext_keep_count": "EXT_KEEP", "ext_full_count": "EXT_FULL",
}

# An alarm is useful/harmful if window accuracy moves by at least this much.
ALARM_USEFUL_DELTA = 0.01


def full_windows(windows: pd.DataFrame) -> pd.DataFrame:
    """Rows of windows.csv that span a full window (the run's longest window length).

    The last window of a run is usually shorter, but its metrics cover the last window_size
    rows, half of them already in the previous window; the runner leaves it out of its run
    means too (RunDetailedRecorder.meanOverWindows).
    """
    if windows is None or windows.empty or "start_instance" not in windows.columns:
        return windows
    keys = [k for k in ["block", "dataset", "variant", "seed"] if k in windows.columns]
    length = windows.end_instance - windows.start_instance + 1
    longest = length.groupby([windows[k] for k in keys]).transform("max")
    return windows[length >= longest]


def ramh_per_100k(df: pd.DataFrame) -> pd.Series:
    """RAM-Hours normalised to a 100k-instance stream, in RAMH_SCALE units."""
    instances = pd.to_numeric(df["instances_mean"], errors="coerce")
    return (pd.to_numeric(df["ram_hours_gb_mean"], errors="coerce")
            / instances * 1e5 * config.RAMH_SCALE)


def add_generator_dynamics(df: pd.DataFrame) -> pd.DataFrame:
    """Split '<Generator>-<Dynamics>' dataset names into two columns."""
    df = df.copy()
    parts = df.dataset.astype(str).str.rsplit("-", n=1, expand=True)
    df["generator"] = parts[0]
    df["dynamics"] = parts[1] if parts.shape[1] > 1 else ""
    return df


def global_alarms(drift_alarms: pd.DataFrame) -> pd.DataFrame:
    """Rows of drift_alarms.csv that are global alarms (the ones that trigger adaptation)."""
    if drift_alarms is None or drift_alarms.empty or "global_alarm" not in drift_alarms.columns:
        return drift_alarms
    return drift_alarms[drift_alarms.global_alarm == 1]


def alarms_per_run(drift_alarms: pd.DataFrame, runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean global-alarm count per (dataset, variant), averaged across seeds.

    runs: any frame with dataset, variant and seed columns (windows.csv); its runs without an
    alarm count as 0 instead of dropping out of the mean.
    """
    keys = ["dataset", "variant", "seed"]
    alarms = global_alarms(drift_alarms)
    if alarms is None or len(alarms) == 0:
        return pd.DataFrame()
    counts = alarms.groupby(keys).size().rename("alarm_count")
    if runs is not None and not runs.empty and set(keys) <= set(runs.columns):
        index = pd.MultiIndex.from_frame(runs[keys].drop_duplicates())
        counts = counts.reindex(index.union(counts.index), fill_value=0)
    counts = counts.reset_index()
    return counts.groupby(["dataset", "variant"], as_index=False).alarm_count.mean()


def alarm_delta(drift_alarms: pd.DataFrame) -> pd.DataFrame:
    """Alarms with delta_acc = window accuracy after minus before the alarm."""
    need = {"window_accuracy_before", "window_accuracy_after"}
    if drift_alarms is None or drift_alarms.empty or not need.issubset(drift_alarms.columns):
        return pd.DataFrame()
    df = global_alarms(drift_alarms).copy()
    df["delta_acc"] = (pd.to_numeric(df.window_accuracy_after, errors="coerce")
                       - pd.to_numeric(df.window_accuracy_before, errors="coerce"))
    return df.dropna(subset=["delta_acc"])


def recovery_table(recovery: pd.DataFrame) -> pd.DataFrame:
    """Mean recovery length, max drop and area per (dataset, variant), over the known drifts.

    recovery_time.csv has one row per known drift of the stream, the same for every variant;
    NO_DROP has length 0 and UNRECOVERED its censored length, so every drift counts.
    """
    if recovery is None or len(recovery) == 0:
        return pd.DataFrame()
    recovery = recovery.copy()
    if "recovery_length" in recovery.columns:
        recovery.loc[recovery["recovery_length"] < 0, "recovery_length"] = np.nan
    specs = {
        "mean_recovery_length": "recovery_length",
        "mean_max_drop": "max_drop",
        "mean_area": "area_under_recovery_curve",
    }
    named = {out: (src, "mean") for out, src in specs.items() if src in recovery.columns}
    named["drift_count"] = ("drift_id", "count")
    return recovery.groupby(["dataset", "variant"], as_index=False).agg(**named)


def adaptation_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Summed action counters and event count per (dataset, variant)."""
    if events is None or len(events) == 0:
        return pd.DataFrame()
    cols = [c for c in ACTION_COLS if c in events.columns]
    grouped = events.groupby(["dataset", "variant"], as_index=False)
    agg = grouped[cols].sum()
    agg["n_events"] = grouped.size()["size"].values
    return agg


def feature_selection_summary(feat_sel: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, variant), over selection events; the selected count is in the block summary."""
    if feat_sel is None or len(feat_sel) == 0:
        return pd.DataFrame()
    return (feat_sel
            .groupby(["dataset", "variant"], as_index=False)
            .agg(mean_jaccard=("jaccard_to_previous", "mean"),
                 mean_stability=("stability_ratio", "mean"),
                 num_changes=("trigger_type", "count")))


def is_static_selection(feat_sel: pd.DataFrame) -> bool:
    """True when the selection never changes after the initial one."""
    if feat_sel is None or len(feat_sel) == 0 or "trigger_type" not in feat_sel.columns:
        return True
    return set(feat_sel.trigger_type.unique()) <= {"initial"}


def explode_per_learner(events: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, learner) from the pipe-encoded per-learner columns."""
    if events is None or events.empty or "per_learner_action" not in events.columns:
        return pd.DataFrame()
    sub = events[events.per_learner_action.notna() & (events.per_learner_action != "")]
    if sub.empty:
        return pd.DataFrame()
    id_cols = [c for c in ["dataset", "variant", "model", "selector", "detector", "seed",
                           "instance_index", "event_type"] if c in sub.columns]
    rows = []
    for r in sub.itertuples(index=False):
        actions = str(getattr(r, "per_learner_action", "")).split("|")
        overlaps = loaders.parse_pipe_int(getattr(r, "per_learner_overlap", ""))
        subspaces = loaders.parse_pipe_int(getattr(r, "per_learner_subspace", ""))
        base = {c: getattr(r, c) for c in id_cols}
        for i, a in enumerate(actions):
            if not a:
                continue
            row = dict(base)
            row["learner"] = i
            row["action"] = a
            row["overlap"] = overlaps[i] if i < len(overlaps) else np.nan
            row["subspace"] = subspaces[i] if i < len(subspaces) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def noise_feature_indices(dataset: str, total_features: int) -> list[int]:
    """Indices of the injected noise features (the last N)."""
    n = config.NOISE_FEATURES.get(dataset, 0)
    if n <= 0 or total_features <= 0:
        return []
    n = min(n, total_features)
    return list(range(total_features - n, total_features))
