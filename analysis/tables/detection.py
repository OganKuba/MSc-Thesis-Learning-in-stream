"""Drift detection quality from drift_alarms.csv and the known drift positions (E5).

For a drift centred at c with width w, the detection window starts at s = c - w/2 (s = c for an
abrupt drift) and lasts half a segment (half the distance between drift centres). The first global
alarm inside the window detects the drift, with delay = alarm - s. Every other alarm, including
further alarms inside an already detected window, is a false alarm. A missed drift counts with the
full window length as its delay, so a detector cannot look fast by missing drifts.

The recorded global alarm is raised after the Level-2 post-alarm window (kswin_window = 200 rows
by default) has been collected, so every delay includes that constant; it does not change the
comparison between detectors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config

RUN_KEYS = ["dataset", "variant", "seed"]


def drift_windows(dataset: str) -> list[tuple[float, float]] | None:
    """(start, end) detection windows of a dataset with known positions, else None."""
    points = config.DRIFT_POINTS_E4E5.get(dataset)
    if not isinstance(points, list) or not points:
        return None
    width = config.DRIFT_WIDTH.get(dataset, 1)
    gaps = np.diff([0] + list(points))
    tol = float(np.min(gaps)) / 2.0
    out = []
    for c in points:
        start = c - (width / 2.0 if width > 1 else 0.0)
        out.append((start, start + tol))
    return out


def run_detection(alarms: np.ndarray, windows: list[tuple[float, float]], instances: float) -> dict:
    """Detected drifts, mean delay (misses at the window length), false alarms per 10k rows."""
    alarms = np.sort(np.asarray(alarms, dtype=float))
    used = np.zeros(len(alarms), dtype=bool)
    delays, detected = [], 0
    for start, end in windows:
        hit = np.where((alarms >= start) & (alarms < end) & ~used)[0]
        if len(hit):
            used[hit[0]] = True
            delays.append(alarms[hit[0]] - start)
            detected += 1
        else:
            delays.append(end - start)
    false_alarms = int((~used).sum())
    return {
        "drifts": len(windows),
        "detected": detected,
        "miss_rate": 1.0 - detected / len(windows),
        "detection_delay": float(np.mean(delays)),
        "delay_detected": float(np.mean([d for d, (s, e) in zip(delays, windows) if d < e - s]))
        if detected else np.nan,
        "false_alarms_per_10k": false_alarms / max(instances, 1.0) * 1e4,
    }


def per_run_detection(drift_alarms: pd.DataFrame, summary_runs: pd.DataFrame) -> pd.DataFrame:
    """One row per run on a dataset with known drift positions.

    summary_runs: (dataset, variant, seed, instances) of every run, so runs without any alarm are
    included (all drifts missed).
    """
    rows = []
    alarms = drift_alarms if drift_alarms is not None else pd.DataFrame(columns=RUN_KEYS + ["instance_index"])
    if "global_alarm" in alarms.columns:
        alarms = alarms[alarms.global_alarm == 1]
    grouped = {k: g.instance_index.values for k, g in alarms.groupby(RUN_KEYS)}
    for r in summary_runs.itertuples(index=False):
        windows = drift_windows(r.dataset)
        if windows is None:
            continue
        res = run_detection(grouped.get((r.dataset, r.variant, r.seed), np.array([])),
                            windows, float(r.instances))
        rows.append({"dataset": r.dataset, "variant": r.variant, "seed": r.seed, **res})
    return pd.DataFrame(rows)
