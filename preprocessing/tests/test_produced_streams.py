"""Read-only checks of the produced CSV/ARFF files (skipped when a file is missing)."""
import numpy as np
import pandas as pd
import pytest

import config
from tests.conftest import read_header

PRE = config.ROOT


def _need(path):
    if not path.exists():
        pytest.skip(f"{path} not produced")
    return path


def _data_lines(path, limit=None):
    out, on = [], False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if on:
                out.append(line.rstrip("\n"))
                if limit and len(out) >= limit:
                    break
            elif line.lower().startswith("@data"):
                on = True
    return out


def _ndata(path):
    n, on = 0, False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if on:
                if line.strip():
                    n += 1
            elif line.lower().startswith("@data"):
                on = True
    return n


def _no_missing_in_data(path):
    on = False
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if on:
                fields = line.rstrip("\n").split(",")
                assert "?" not in fields and "nan" not in line.lower(), line
            elif line.lower().startswith("@data"):
                on = True


# ---------------- Yahoo ----------------
def test_yahoo_csv_block_structure():
    """Yahoo CSV: 80 tickers per date, dates non-decreasing, tickers sorted inside a day, row i-80 = same ticker."""
    df = pd.read_csv(_need(config.YAHOO_FEATURES), usecols=["Date", "Ticker"])
    assert (df.groupby("Date").size() == 80).all()
    assert df["Date"].is_monotonic_increasing
    assert len(df) % 80 == 0
    blocks = df["Ticker"].to_numpy().reshape(-1, 80)
    assert (blocks == blocks[0]).all()
    assert list(blocks[0]) == sorted(config.YAHOO_TICKERS)


def test_yahoo_arff_header_and_data():
    """Yahoo ARFF: 33 numeric features, nominal target last, no '?', rows = CSV rows."""
    attrs = read_header(_need(config.YAHOO_ARFF))
    assert len(attrs) == 34
    assert attrs[-1] == ("target", "{DOWN,NEUTRAL,UP}")
    assert all(t == "NUMERIC" for _, t in attrs[:-1])
    _no_missing_in_data(config.YAHOO_ARFF)
    assert _ndata(config.YAHOO_ARFF) == len(pd.read_csv(config.YAHOO_FEATURES, usecols=["Date"]))


def test_yahoo_label_is_next_day_return_of_same_ticker():
    """Target of row i matches the thresholded daily_return of row i+80 (same ticker, next day)."""
    df = pd.read_csv(_need(config.YAHOO_FEATURES), nrows=80 * 60)
    nxt = df["daily_return"].shift(-80).iloc[:-80]
    cur = df["target"].iloc[:-80]
    clear = (nxt - 0.005).abs() > 1e-6
    clear &= (nxt + 0.005).abs() > 1e-6
    exp = np.where(nxt > 0.005, "UP", np.where(nxt < -0.005, "DOWN", "NEUTRAL"))
    assert (cur[clear].to_numpy() == exp[clear.to_numpy()]).all()


def test_yahoo_lag_columns_match_previous_day_rows():
    """daily_return_lag1 of row i equals daily_return of row i-80 (same ticker)."""
    df = pd.read_csv(_need(config.YAHOO_FEATURES), nrows=80 * 40)
    np.testing.assert_allclose(df["daily_return_lag1"].iloc[80:].to_numpy(), df["daily_return"].iloc[:-80].to_numpy(), atol=1e-12)


def test_yahoo_reg_arff():
    """Yahoo regression ARFF: 33 numeric features + next_return last, no '?', next_return = daily_return 80 rows later."""
    path = _need(config.YAHOO_REG_ARFF)
    attrs = read_header(path)
    assert len(attrs) == 34 and attrs[-1] == ("next_return", "NUMERIC")
    assert all(t == "NUMERIC" for _, t in attrs)
    _no_missing_in_data(path)
    names = [a for a, _ in attrs]
    rows = [l.split(",") for l in _data_lines(path, limit=80 * 10)]
    assert len(rows) == 800
    dr = [float(r[names.index("daily_return")]) for r in rows]
    nr = [float(r[-1]) for r in rows]
    np.testing.assert_allclose(nr[:-80], dr[80:], rtol=1e-6, atol=1e-9)
    n_csv = len(pd.read_csv(config.YAHOO_FEATURES, usecols=["Date"]))
    assert _ndata(path) == n_csv - 80


# ---------------- NYC ----------------
def test_nyc_csv_block_structure():
    """NYC CSV: 20 zones per hour, time non-decreasing, same zone order each hour, row i-20 = same zone."""
    df = pd.read_csv(_need(config.NYC_FEATURES), usecols=["timestamp", "zone_id", "trip_count", "trip_count_lag1"],
                     parse_dates=["timestamp"])
    assert (df.groupby("timestamp").size() == 20).all()
    assert df["timestamp"].is_monotonic_increasing
    z = df["zone_id"].to_numpy().reshape(-1, 20)
    assert (z == z[0]).all()
    assert list(z[0]) == sorted(z[0])
    ts = df["timestamp"].to_numpy()
    consecutive = (ts[20:] - ts[:-20]) == np.timedelta64(1, "h")
    lag = df["trip_count_lag1"].to_numpy()[20:]
    prev = df["trip_count"].to_numpy()[:-20]
    assert consecutive.sum() > 1000
    assert (lag[consecutive] == prev[consecutive]).all()


def test_nyc_arff_header_and_data():
    """NYC ARFF: 18 numeric features, target demand_level {HIGH,LOW} last, no '?', rows = CSV rows."""
    attrs = read_header(_need(config.NYC_ARFF))
    assert len(attrs) == 19
    assert attrs[-1] == ("demand_level", "{HIGH,LOW}")
    assert all(t == "NUMERIC" for _, t in attrs[:-1])
    assert not {"timestamp", "zone_id", "trip_count"} & {a for a, _ in attrs}
    _no_missing_in_data(config.NYC_ARFF)
    assert _ndata(config.NYC_ARFF) == len(pd.read_csv(config.NYC_FEATURES, usecols=["zone_id"]))


def test_nyc_arff_labels_match_csv():
    """First ARFF labels equal the CSV demand_level in the same order."""
    _need(config.NYC_ARFF)
    csv = pd.read_csv(config.NYC_FEATURES, nrows=2000)
    lines = _data_lines(config.NYC_ARFF, limit=2000)
    assert [l.rsplit(",", 1)[1] for l in lines] == csv["demand_level"].tolist()


def test_nyc_reg_arff():
    """NYC regression ARFF: 18 numeric features + trip_count last, no '?', same row count as features CSV."""
    path = _need(config.NYC_REG_ARFF)
    attrs = read_header(path)
    assert len(attrs) == 19 and attrs[-1] == ("trip_count", "NUMERIC")
    assert all(t == "NUMERIC" for _, t in attrs)
    _no_missing_in_data(path)
    assert _ndata(path) == len(pd.read_csv(config.NYC_FEATURES, usecols=["zone_id"]))


def test_nyc_aggregated_has_complete_grid_and_halved_dst_hour():
    """Aggregated CSV: 20-zone feature stream has no spring 02:00 hour; autumn 01:00 occurs once per zone."""
    df = pd.read_csv(_need(config.NYC_FEATURES), usecols=["timestamp", "zone_id"], parse_dates=["timestamp"])
    ts = set(df["timestamp"].unique())
    for t in ["2022-03-13 02:00", "2023-03-12 02:00", "2024-03-10 02:00"]:
        assert np.datetime64(t) not in ts
    assert not df.duplicated(["timestamp", "zone_id"]).any()


# ---------------- NHTS ----------------
def test_nhts_arff_header_and_data():
    """NHTS ARFF: 14 features, excluded columns absent, nominal code domains, target last, no '?'."""
    attrs = read_header(_need(config.NHTS_ARFF))
    names = [a for a, _ in attrs]
    types = dict(attrs)
    assert len(attrs) == 15 and names[-1] == "mode_target"
    assert not {"edition_boundary", "trip_duration", "avg_speed"} & set(names)
    assert types["mode_target"] == "{ACTIVE,PRIVATE_VEHICLE,PUBLIC_TRANSIT}"
    assert types["trip_purpose"] == "{1,2,3,4,5,6,7,8,9}"
    assert types["age_group"] == "{0,1,2,3,4}"
    assert types["education"] == "{0,1,2,3,4,5}"
    for c in ("worker", "driver", "urban_rural"):
        assert types[c] == "{0,1}"
    numeric = {"trip_distance", "num_persons", "departure_hour", "day_of_week", "hh_size", "hh_vehicles",
               "hh_workers", "urban_x_vehicles"}
    assert {c for c, t in attrs if t == "NUMERIC"} == numeric
    _no_missing_in_data(config.NHTS_ARFF)
    assert _ndata(config.NHTS_ARFF) == len(pd.read_csv(config.NHTS_FEATURES, usecols=["mode_target"]))


def test_nhts_csv_domains_and_order():
    """NHTS CSV: avg_speed <= 150, no NaN, category codes in domain, editions contiguous and ascending."""
    df = pd.read_csv(_need(config.NHTS_FEATURES))
    assert not df.isna().any().any()
    assert df["avg_speed"].between(0, 150).all()
    assert df["trip_purpose"].isin(range(1, 10)).all()
    assert df["age_group"].isin(range(5)).all()
    assert df["education"].isin(range(6)).all()
    for c in ("worker", "driver", "urban_rural"):
        assert df[c].isin([0, 1]).all()
    assert df["edition_boundary"].iloc[0] == 0
    assert df["edition_boundary"].sum() == 2          # 2009 -> 2017 -> 2022
    assert df["trip_distance"].between(0, 200).all()
    assert df["departure_hour"].between(0, 23).all()
