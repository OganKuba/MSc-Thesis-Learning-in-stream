"""NYC taxi: DST handling in aggregation, causal demand features, expanding-median label, ARFF builders."""
import numpy as np
import pandas as pd
import pytest

import config
from nyc_taxi import aggregate as agg
from nyc_taxi import features as nf
from nyc_taxi import build_stream as ns
import build_regression_arff as bra
from tests.conftest import parse_arff


# ---------- aggregation / DST ----------
@pytest.mark.parametrize("ts", ["2022-11-06 01:00", "2023-11-05 01:00", "2024-11-03 01:00"])
def test_autumn_dst_hour_is_ambiguous(ts):
    """The repeated 01:00 hour of the autumn fall-back is flagged ambiguous."""
    assert agg._ambiguous_hours(pd.Series(pd.to_datetime([ts]))).tolist() == [True]


@pytest.mark.parametrize("ts", [
    "2022-11-06 00:00", "2022-11-06 02:00", "2022-03-13 01:00", "2022-03-13 03:00",
    "2022-03-13 02:00", "2023-03-12 02:00", "2024-03-10 02:00", "2022-07-15 01:00", "2023-06-01 12:00"])
def test_other_hours_not_ambiguous(ts):
    """Ordinary hours, hours around spring-forward and the non-existent spring hour are not ambiguous."""
    assert agg._ambiguous_hours(pd.Series(pd.to_datetime([ts]))).tolist() == [False]


def test_hour_grid_skips_nonexistent_spring_hour():
    """Spring 02:00 hours are absent, autumn 01:00 appears once, 3 years of hours minus 3."""
    grid = agg._hour_grid()
    for ts in ["2022-03-13 02:00", "2023-03-12 02:00", "2024-03-10 02:00"]:
        assert pd.Timestamp(ts) not in grid
    assert pd.Timestamp("2022-11-06 01:00") in grid
    assert grid.is_unique and grid.is_monotonic_increasing
    assert len(grid) == 1096 * 24 - 3


def test_complete_hours_halves_ambiguous_count(monkeypatch):
    """Count 74 in the merged autumn 01:00 hour becomes 37; neighbouring hours are untouched; gaps are 0."""
    monkeypatch.setattr(config, "NYC_DEMAND_ZONES", [7])
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2022-11-06 00:00", "2022-11-06 01:00", "2022-11-06 02:00"]),
        "zone_id": 7, "trip_count": [74, 74, 74],
        "avg_trip_distance": 1.0, "avg_trip_duration": 2.0, "avg_fare_amount": 3.0, "avg_tip_pct": 4.0,
    })
    out = agg._complete_hours(df).set_index("timestamp")
    assert out.loc["2022-11-06 01:00", "trip_count"] == 37
    assert out.loc["2022-11-06 00:00", "trip_count"] == 74
    assert out.loc["2022-11-06 02:00", "trip_count"] == 74
    assert out.loc["2022-11-06 03:00", "trip_count"] == 0
    assert pd.isna(out.loc["2022-11-06 03:00", "avg_fare_amount"])
    assert pd.Timestamp("2022-03-13 02:00") not in out.index


def test_complete_hours_one_row_per_zone_hour(monkeypatch):
    """Output has one row per (zone, hour) of the grid for every demand zone."""
    monkeypatch.setattr(config, "NYC_DEMAND_ZONES", [1, 2])
    out = agg._complete_hours(pd.DataFrame(columns=agg.OUTPUT_COLS).astype(
        {"zone_id": int, "trip_count": int, "timestamp": "datetime64[ns]"}))
    assert len(out) == 2 * len(agg._hour_grid())
    assert not out.duplicated(["zone_id", "timestamp"]).any()
    assert (out["trip_count"] == 0).all()


# ---------- features ----------
HOURS = 70
AVG = ["avg_trip_distance", "avg_trip_duration", "avg_fare_amount", "avg_tip_pct"]


def _frame(seed=3):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2022-05-02 00:00", periods=HOURS, freq="h")  # a Monday, no DST
    rows = []
    for z in (1, 2, 3):
        for t in ts:
            rows.append({"zone_id": z, "timestamp": t, "trip_count": int(rng.integers(5, 200)),
                         **{c: float(rng.uniform(1, 30)) for c in AVG}})
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


def _counts(raw, z):
    return raw[raw.zone_id == z].sort_values("timestamp")["trip_count"].to_numpy(float)


FEATS = nf._FEATURE_COLS


def test_output_order_rows_and_columns(nyc_zones):
    """Rows ordered by time then zone, 20-style fixed block (2 zones), warm-up of 24 h per zone dropped."""
    out = nf.add_features(_frame())
    assert len(FEATS) == 18
    assert {"timestamp", "zone_id", "trip_count", "demand_level"} <= set(out.columns)
    assert set(out["zone_id"]) == {1, 2}
    assert (out.groupby("timestamp").size() == 2).all()
    assert out.sort_values(["timestamp", "zone_id"]).index.equals(out.index)
    assert out["timestamp"].min() == pd.Timestamp("2022-05-02") + pd.Timedelta(hours=24)
    assert len(out) == 2 * (HOURS - 24)
    assert not out[FEATS].isna().any().any()


def test_demand_lags_and_rolling_exclude_current_hour(nyc_zones):
    """lag1/lag2 and rolling mean/std windows are computed over hours strictly before t (hand-computed)."""
    raw = _frame()
    out = nf.add_features(raw)
    for z in (1, 2):
        c = _counts(raw, z)
        o = out[out.zone_id == z].reset_index(drop=True)
        for j in range(len(o)):
            t = 24 + j
            assert o.loc[j, "trip_count"] == c[t]
            assert o.loc[j, "trip_count_lag1"] == c[t - 1]
            assert o.loc[j, "trip_count_lag2"] == c[t - 2]
            assert o.loc[j, "rolling_mean_4h"] == pytest.approx(c[t - 4:t].mean())
            assert o.loc[j, "rolling_mean_12h"] == pytest.approx(c[t - 12:t].mean())
            assert o.loc[j, "rolling_mean_24h"] == pytest.approx(c[t - 24:t].mean())
            assert o.loc[j, "rolling_std_24h"] == pytest.approx(c[t - 24:t].std(ddof=1))


def test_neighbor_demand_is_previous_hour_mean_of_touching_zones(nyc_zones):
    """neighbor_avg_demand_lag1 = mean over touching zones of their trip_count at t-1."""
    raw = _frame()
    out = nf.add_features(raw)
    c = {z: _counts(raw, z) for z in (1, 2, 3)}
    for z, nb in config.ZONE_NEIGHBORS.items():
        o = out[out.zone_id == z].reset_index(drop=True)
        for j in (0, 5, 20):
            t = 24 + j
            assert o.loc[j, "neighbor_avg_demand_lag1"] == pytest.approx(np.mean([c[n][t - 1] for n in nb]))


def test_lagged_trip_averages_use_previous_hour_with_ffill(nyc_zones):
    """avg_*_lag1 = previous hour's average; an empty previous hour carries the last observed value."""
    raw = _frame()
    ts = pd.Timestamp("2022-05-02") + pd.Timedelta(hours=40)
    raw.loc[(raw.zone_id == 1) & (raw.timestamp == ts), AVG] = np.nan
    out = nf.add_features(raw)
    r1 = raw[raw.zone_id == 1].sort_values("timestamp").reset_index(drop=True)
    o = out[out.zone_id == 1].set_index("timestamp")
    assert o.loc[ts, "avg_fare_amount_lag1"] == pytest.approx(r1.loc[39, "avg_fare_amount"])
    nxt = ts + pd.Timedelta(hours=1)
    assert o.loc[nxt, "avg_fare_amount_lag1"] == pytest.approx(r1.loc[39, "avg_fare_amount"])  # ffilled
    t2 = ts + pd.Timedelta(hours=2)
    assert o.loc[t2, "avg_fare_amount_lag1"] == pytest.approx(r1.loc[41, "avg_fare_amount"])


def test_label_is_expanding_median_of_past_hours(nyc_zones):
    """demand_level = HIGH iff trip_count > median of the zone's strictly earlier counts."""
    raw = _frame()
    out = nf.add_features(raw)
    for z in (1, 2):
        c = _counts(raw, z)
        o = out[out.zone_id == z].reset_index(drop=True)
        for j in range(len(o)):
            t = 24 + j
            expect = "HIGH" if c[t] > np.median(c[:t]) else "LOW"
            assert o.loc[j, "demand_level"] == expect


def test_calendar_features(nyc_zones):
    """sin/cos hour & dow, weekend flag, hour_since_midnight follow the clock (hand values)."""
    out = nf.add_features(_frame())
    r = out[(out.zone_id == 1) & (out.timestamp == "2022-05-03 06:00")].iloc[0]  # Tuesday 06:00
    assert r["sin_hour"] == pytest.approx(1.0) and r["cos_hour"] == pytest.approx(0.0, abs=1e-12)
    assert r["sin_dow"] == pytest.approx(np.sin(2 * np.pi * 1 / 7))
    assert r["cos_dow"] == pytest.approx(np.cos(2 * np.pi * 1 / 7))
    assert r["is_weekend"] == 0 and r["hour_since_midnight"] == 6
    assert (out.loc[out.timestamp.dt.dayofweek >= 5, "is_weekend"] == 1).all()


def test_holiday_flag_actual_dates():
    """Major holidays flagged on their actual dates only (no observed-day shift)."""
    days = pd.Series(pd.to_datetime(["2022-12-25", "2022-12-26", "2022-11-24", "2022-07-04",
                                     "2022-06-19", "2022-06-20", "2022-05-30", "2022-05-10"]))
    assert nf._is_holiday(days).tolist() == [1, 0, 1, 1, 1, 0, 1, 0]


@pytest.mark.parametrize("h", [30, 45, 60])
def test_no_lookahead_future_hours_do_not_change_past(nyc_zones, h):
    """Changing every row after hour h leaves all rows (features and label) up to h unchanged."""
    raw = _frame()
    cut = pd.Timestamp("2022-05-02") + pd.Timedelta(hours=h)
    mod = raw.copy()
    fut = mod.timestamp > cut
    mod.loc[fut, "trip_count"] = mod.loc[fut, "trip_count"] * 3 + 11
    mod.loc[fut, AVG] = 999.0
    a, b = nf.add_features(raw), nf.add_features(mod)
    pd.testing.assert_frame_equal(a[a.timestamp <= cut].reset_index(drop=True),
                                  b[b.timestamp <= cut].reset_index(drop=True))


def test_current_hour_values_do_not_change_its_features(nyc_zones):
    """Changing hour t's own count and averages changes only its label/count, never its features."""
    raw = _frame()
    t = pd.Timestamp("2022-05-02") + pd.Timedelta(hours=50)
    mod = raw.copy()
    m = mod.timestamp == t
    mod.loc[m, "trip_count"] = 100000
    mod.loc[m, AVG] = 12345.0
    a, b = nf.add_features(raw), nf.add_features(mod)
    sel = lambda d: d[d.timestamp == t][FEATS].reset_index(drop=True)
    pd.testing.assert_frame_equal(sel(a), sel(b))
    assert (b[b.timestamp == t]["demand_level"] == "HIGH").all()


def test_stream_arff_drops_ids_and_count(tmp_path, monkeypatch, nyc_zones):
    """NYC ARFF excludes timestamp/zone_id/trip_count, target demand_level last, nominal HIGH/LOW."""
    feats = nf.add_features(_frame())
    csv, arff = tmp_path / "f.csv", tmp_path / "n.arff"
    feats.to_csv(csv, index=False)
    monkeypatch.setattr(config, "NYC_FEATURES", csv)
    monkeypatch.setattr(config, "NYC_ARFF", arff)
    ns.build_stream()
    _, attrs, rows = parse_arff(arff)
    names = [a[0] for a in attrs]
    assert names == FEATS + ["demand_level"]
    assert dict(attrs)["demand_level"] == "{HIGH,LOW}"
    assert len(rows) == len(feats)
    assert [r[-1] for r in rows] == feats["demand_level"].tolist()


def test_regression_arff_target_trip_count_and_features(tmp_path, monkeypatch, nyc_zones):
    """NYC regression ARFF: 18 numeric features, trip_count last, same row order as the stream."""
    feats = nf.add_features(_frame())
    csv, arff = tmp_path / "f.csv", tmp_path / "r.arff"
    feats.to_csv(csv, index=False)
    monkeypatch.setattr(config, "NYC_FEATURES", csv)
    monkeypatch.setattr(config, "NYC_REG_ARFF", arff)
    bra.build_nyc()
    _, attrs, rows = parse_arff(arff)
    assert len(attrs) == 19 and all(t == "NUMERIC" for _, t in attrs)
    assert attrs[-1][0] == "trip_count"
    assert [float(r[-1]) for r in rows] == feats["trip_count"].tolist()
