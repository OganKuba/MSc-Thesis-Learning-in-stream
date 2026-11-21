import numpy as np
import pandas as pd
import pytest

from analysis import config
from analysis.common import aggregate


def test_full_windows_drops_short_last_window_per_run():
    """Expected by hand: run1 lengths 100,100,50 -> last dropped; run2 lengths 50,50 -> both kept."""
    w = pd.DataFrame({
        "block": "E1", "dataset": "D", "variant": "A", "seed": [1, 1, 1, 2, 2],
        "start_instance": [0, 100, 200, 0, 50], "end_instance": [99, 199, 249, 49, 99], "x": range(5)})
    out = aggregate.full_windows(w)
    assert list(out.x) == [0, 1, 3, 4]


def test_full_windows_passthrough_without_columns():
    """Expected: frame without start_instance returned unchanged; None stays None."""
    df = pd.DataFrame({"a": [1]})
    assert aggregate.full_windows(df) is df
    assert aggregate.full_windows(None) is None


def test_recovery_table_negative_to_nan_no_drop_kept():
    """Expected by hand: lengths [-1,0,10] -> mean over {0,10}=5; drops mean .2; count 3."""
    r = pd.DataFrame({"dataset": "D", "variant": "A", "drift_id": [1, 2, 3],
                      "recovery_length": [-1, 0, 10], "max_drop": [0.0, 0.2, 0.4],
                      "area_under_recovery_curve": [1.0, 2.0, 3.0]})
    out = aggregate.recovery_table(r).iloc[0]
    assert out.mean_recovery_length == pytest.approx(5.0)
    assert out.mean_max_drop == pytest.approx(0.2)
    assert out.mean_area == pytest.approx(2.0)
    assert out.drift_count == 3


def test_recovery_table_groups_and_empty():
    """Expected: one row per (dataset, variant); empty input -> empty frame."""
    r = pd.DataFrame({"dataset": ["D", "D", "E"], "variant": ["A", "B", "A"], "drift_id": [1, 1, 1],
                      "recovery_length": [4, 8, 6]})
    out = aggregate.recovery_table(r)
    assert len(out) == 3 and "mean_max_drop" not in out.columns
    assert aggregate.recovery_table(pd.DataFrame()).empty


def test_recovery_table_does_not_mutate_input():
    """Expected: the caller's frame keeps its negative values."""
    r = pd.DataFrame({"dataset": "D", "variant": "A", "drift_id": [1], "recovery_length": [-1]})
    aggregate.recovery_table(r)
    assert r.recovery_length.iloc[0] == -1


def test_ramh_per_100k():
    """Expected by hand: ram_hours / instances * 1e5 * RAMH_SCALE; non-numeric -> NaN."""
    df = pd.DataFrame({"instances_mean": [50_000, 200_000, "x"], "ram_hours_gb_mean": [2e-3, 3e-3, 1.0]})
    out = aggregate.ramh_per_100k(df)
    assert out.iloc[0] == pytest.approx(2e-3 / 5e4 * 1e5 * config.RAMH_SCALE)
    assert out.iloc[1] == pytest.approx(3e-3 / 2e5 * 1e5 * config.RAMH_SCALE)
    assert np.isnan(out.iloc[2])
