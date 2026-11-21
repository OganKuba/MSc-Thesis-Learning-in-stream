"""Yahoo feature builder: causality, lags, target, per-day completeness, ARFF/regression builders."""
import numpy as np
import pandas as pd
import pytest

import config
from yahoo_finance import features as yf
from yahoo_finance import build_stream as ys
import build_regression_arff as bra
from tests.conftest import parse_arff


def _ohlcv(n=80, seed=1, start="2020-01-01"):
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    open_ = close * (1 + rng.normal(0, 0.003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    vol = rng.integers(1_000, 5_000, n).astype(float)
    idx = pd.bdate_range(start, periods=n, name="Date")
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                         "Adj Close": close * 0.99, "Volume": vol}, index=idx)


def test_feature_columns_and_count():
    """Output has exactly the 33 declared features plus target, no raw OHLCV."""
    out = yf.add_features(_ohlcv())
    assert len(yf.FEATURE_COLS) == 33
    assert list(out.columns) == yf.FEATURE_COLS + ["target"]
    assert not out.isna().any().any()


def test_warmup_and_last_row_dropped():
    """First 26 rows (warm-up) and the last row (no next-day label) are dropped."""
    raw = _ohlcv()
    out = yf.add_features(raw)
    assert out.index.min() == raw.index[26]
    assert out.index.max() == raw.index[-2]


def test_too_short_input_gives_empty_frame():
    """Input with <= warm-up + 1 rows yields no rows."""
    assert len(yf.add_features(_ohlcv(n=27))) == 0


@pytest.mark.parametrize("k", [40, 55, 70])
def test_no_lookahead_future_rows_do_not_change_past(k):
    """Altering rows from position k on leaves features of rows before k (and labels before k-1) unchanged."""
    raw = _ohlcv()
    base = yf.add_features(raw)
    mod = raw.copy()
    rng = np.random.default_rng(99)
    for col in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        mod.iloc[k:, mod.columns.get_loc(col)] *= rng.uniform(0.5, 2.0, len(mod) - k)
    new = yf.add_features(mod)
    cutoff = raw.index[k]
    pd.testing.assert_frame_equal(base[base.index < cutoff][yf.FEATURE_COLS], new[new.index < cutoff][yf.FEATURE_COLS])
    # the label of day k-1 legitimately uses day k, so labels are compared strictly before k-1
    safe = raw.index[k - 1]
    assert (base.loc[base.index < safe, "target"] == new.loc[new.index < safe, "target"]).all()


def test_features_of_row_t_do_not_depend_on_tomorrow():
    """Changing only day t+1 changes the target of day t but none of its features."""
    raw = _ohlcv()
    t = 50
    mod = raw.copy()
    mod.iloc[t + 1:, :] = mod.iloc[t + 1:, :] * 1.3
    a, b = yf.add_features(raw), yf.add_features(mod)
    d = raw.index[t]
    pd.testing.assert_series_equal(a.loc[d, yf.FEATURE_COLS], b.loc[d, yf.FEATURE_COLS])


def test_lag_features_equal_shifted_values():
    """daily_return_lagk is the adjusted-close return k days earlier (hand formula on raw data)."""
    raw = _ohlcv()
    out = yf.add_features(raw)
    ret = raw["Adj Close"].pct_change()
    for k in range(1, 6):
        np.testing.assert_allclose(out[f"daily_return_lag{k}"], ret.shift(k).loc[out.index])
    np.testing.assert_allclose(out["daily_return"], ret.loc[out.index])


def test_simple_formulas_hand_computed():
    """gap, hl_range, close_location, Momentum_10_pct, SMA_5_dist follow their definitions on raw values."""
    raw = _ohlcv()
    out = yf.add_features(raw)
    d = out.index[3]
    i = raw.index.get_loc(d)
    r = raw.iloc[i]
    assert out.loc[d, "gap"] == pytest.approx(r["Open"] / raw["Close"].iloc[i - 1] - 1)
    assert out.loc[d, "hl_range"] == pytest.approx((r["High"] - r["Low"]) / r["Close"])
    assert out.loc[d, "close_location"] == pytest.approx((r["Close"] - r["Low"]) / (r["High"] - r["Low"]))
    assert out.loc[d, "Momentum_10_pct"] == pytest.approx(r["Close"] / raw["Close"].iloc[i - 10] - 1)
    assert out.loc[d, "SMA_5_dist"] == pytest.approx(r["Close"] / raw["Close"].iloc[i - 4:i + 1].mean() - 1)
    assert out.loc[d, "Volume_zscore"] == pytest.approx(
        (r["Volume"] - raw["Volume"].iloc[i - 19:i + 1].mean()) / (raw["Volume"].iloc[i - 19:i + 1].std() + 1e-9))


def test_target_is_next_day_thresholded_return():
    """target = UP/DOWN/NEUTRAL from next-day Adj Close return with +-0.5% thresholds."""
    raw = _ohlcv()
    adj = raw["Adj Close"].copy()
    d = {30: 1.01, 31: 0.99, 32: 1.001}  # returns of day j+1... applied to prices at those positions
    base = 100.0
    vals = np.full(len(raw), base)
    for j in range(1, len(raw)):
        vals[j] = vals[j - 1] * d.get(j, 1.0)
    raw["Adj Close"] = vals
    out = yf.add_features(raw)
    # next-day return of day 29 is +1% (UP), of day 30 is -1% (DOWN), of day 31 is +0.1% (NEUTRAL)
    assert out.loc[raw.index[29], "target"] == "UP"
    assert out.loc[raw.index[30], "target"] == "DOWN"
    assert out.loc[raw.index[31], "target"] == "NEUTRAL"
    assert out.loc[raw.index[40], "target"] == "NEUTRAL"


def test_compute_all_features_complete_days_and_order(tmp_path, monkeypatch):
    """Only days with every ticker survive; rows are ordered by Date then Ticker (constant block size)."""
    monkeypatch.setattr(config, "YAHOO_RAW", tmp_path / "raw")
    monkeypatch.setattr(config, "YAHOO_FEATURES", tmp_path / "proc" / "f.csv")
    (tmp_path / "raw").mkdir()
    frames = []
    for seed, tk in enumerate(["ZZ", "AA", "MM"]):
        f = _ohlcv(seed=seed + 5).reset_index()
        f["Ticker"] = tk
        frames.append(f)
    missing_date = frames[1]["Date"].iloc[45]
    frames[1] = frames[1][frames[1]["Date"] != missing_date]
    pd.concat(frames).sample(frac=1, random_state=0).to_csv(tmp_path / "raw" / "all_tickers.csv", index=False)
    out = yf.compute_all_features()
    assert missing_date not in set(out["Date"])
    assert (out.groupby("Date").size() == 3).all()
    assert list(out.sort_values(["Date", "Ticker"]).index) == list(out.index)
    assert out["Ticker"].iloc[:3].tolist() == ["AA", "MM", "ZZ"]
    assert pd.read_csv(config.YAHOO_FEATURES).shape == out.shape


def _tiny_features_csv(path):
    rows = []
    for d in range(3):
        for t, tk in enumerate(["AAA", "BBB"]):
            rows.append({"Date": f"2020-01-0{d + 1}", "gap": 0.0, "daily_return": 0.1 * (d + 1) + 0.01 * t,
                         "target": "UP", "Ticker": tk})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_yahoo_stream_arff_drops_ids(tmp_path, monkeypatch):
    """Yahoo ARFF has no Date/Ticker, target last, row order = CSV order."""
    csv, arff = tmp_path / "f.csv", tmp_path / "o.arff"
    _tiny_features_csv(csv)
    monkeypatch.setattr(config, "YAHOO_FEATURES", csv)
    monkeypatch.setattr(config, "YAHOO_ARFF", arff)
    ys.build_stream()
    _, attrs, rows = parse_arff(arff)
    assert [a[0] for a in attrs] == ["gap", "daily_return", "target"]
    assert len(rows) == 6
    assert [float(r[1]) for r in rows] == pytest.approx([0.1, 0.11, 0.2, 0.21, 0.3, 0.31])


def test_regression_target_is_next_day_return_of_same_ticker(tmp_path, monkeypatch):
    """next_return of row i equals daily_return of the same ticker one day later; last day dropped."""
    csv, arff = tmp_path / "f.csv", tmp_path / "o.arff"
    _tiny_features_csv(csv)
    monkeypatch.setattr(config, "YAHOO_FEATURES", csv)
    monkeypatch.setattr(config, "YAHOO_REG_ARFF", arff)
    bra.build_yahoo()
    _, attrs, rows = parse_arff(arff)
    assert [a[0] for a in attrs] == ["gap", "daily_return", "next_return"]
    assert len(rows) == 4  # 2 tickers x 2 days with a successor
    got = [(float(r[1]), float(r[2])) for r in rows]
    assert got == pytest.approx([(0.1, 0.2), (0.11, 0.21), (0.2, 0.3), (0.21, 0.31)])


def test_rsi_and_volume_lags_are_previous_rows():
    """RSI_14_lagk / Volume_zscore_lagk equal the same feature k rows earlier (output is contiguous)."""
    out = yf.add_features(_ohlcv())
    for k in (1, 3, 5):
        np.testing.assert_allclose(out["RSI_14_lag%d" % k].iloc[k:], out["RSI_14"].iloc[:-k])
        np.testing.assert_allclose(out["Volume_zscore_lag%d" % k].iloc[k:], out["Volume_zscore"].iloc[:-k])
