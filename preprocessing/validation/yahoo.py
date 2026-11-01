"""Yahoo Finance: complete ticker x day grid, causal returns, target from adjusted close, scale-free features."""
import numpy as np
import pandas as pd

import config
from validation.core import Paths, Report, check_arff, iqr_spread
from yahoo_finance import features as yf

DATASET = "YahooFinance"
N_TICKERS = len(config.YAHOO_TICKERS)
MAX_IQR_SPREAD = 20.0  # cross-ticker scale ratio allowed for a scale-free feature


def run(report: Report, paths: Paths) -> None:
    feats = pd.read_csv(paths("YAHOO_FEATURES"), parse_dates=["Date"])
    n = len(feats)

    df = check_arff(report, DATASET, paths("YAHOO_ARFF"), len(yf.FEATURE_COLS), "target",
                    ["DOWN", "NEUTRAL", "UP"], expected_rows=n)
    if df is not None:
        same = np.allclose(df["daily_return"].to_numpy(), feats["daily_return"].to_numpy())
        report.add(DATASET, "ARFF rows in the same order as the features CSV", same)

    per_day = feats.groupby("Date")["Ticker"].nunique()
    report.add(DATASET, f"every day has all {N_TICKERS} tickers (one time step = {N_TICKERS} rows)",
               (per_day == N_TICKERS).all() and n % N_TICKERS == 0,
               f"{len(per_day)} days, {n:,} rows, first day {feats['Date'].min().date()}")
    ordered = feats["Date"].is_monotonic_increasing and \
        (feats.groupby("Date")["Ticker"].apply(lambda s: s.is_monotonic_increasing)).all()
    report.add(DATASET, "rows ordered by date, then ticker", ordered)

    by_ticker = feats.sort_values(["Ticker", "Date"])
    prev = by_ticker.groupby("Ticker")["daily_return"].shift(1)
    lag_ok = np.allclose(by_ticker["daily_return_lag1"][prev.notna()], prev.dropna())
    report.add(DATASET, "daily_return_lag1 equals the previous day's return (causal lags)", lag_ok)

    raw = pd.read_csv(config.YAHOO_RAW / "all_tickers.csv", parse_dates=["Date"]).sort_values(["Ticker", "Date"])
    nxt = raw.groupby("Ticker")["Adj Close"].shift(-1) / raw["Adj Close"] - 1
    raw["expected"] = np.select([nxt > yf._UP_THRESHOLD, nxt < yf._DOWN_THRESHOLD], ["UP", "DOWN"], "NEUTRAL")
    merged = feats.merge(raw[["Date", "Ticker", "expected"]], on=["Date", "Ticker"], how="left")
    mismatch = int((merged["target"] != merged["expected"]).sum())
    report.add(DATASET, "target = next-day adjusted-close return, thresholds +-0.5%", mismatch == 0,
               f"{mismatch} mismatches")

    spreads = {c: iqr_spread(feats, "Ticker", c) for c in yf.FEATURE_COLS}
    worst = max(spreads, key=spreads.get)
    report.add(DATASET, f"features comparable across tickers (IQR spread < {MAX_IQR_SPREAD:.0f}x)",
               spreads[worst] < MAX_IQR_SPREAD, f"largest: {worst} {spreads[worst]:.1f}x")

    shares = feats["target"].value_counts(normalize=True)
    report.add(DATASET, "class shares between 20% and 50%", shares.between(0.20, 0.50).all(),
               ", ".join(f"{k} {v:.1%}" for k, v in shares.sort_index().items()))

    reg = check_arff(report, DATASET, paths("YAHOO_REG_ARFF"), len(yf.FEATURE_COLS), "next_return", None)
    if reg is not None:
        report.add(DATASET, f"regression rows form whole days ({N_TICKERS} per step)", len(reg) % N_TICKERS == 0,
                   f"{len(reg):,} rows")
        nxt_ret = by_ticker.groupby("Ticker")["daily_return"].shift(-1)
        expected = by_ticker.assign(nxt=nxt_ret).dropna(subset=["nxt"]).sort_values(["Date", "Ticker"])["nxt"]
        report.add(DATASET, "regression target = next day's return of the same ticker",
                   len(expected) == len(reg) and np.allclose(expected.to_numpy(), reg["next_return"].to_numpy()))
