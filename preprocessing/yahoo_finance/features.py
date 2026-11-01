import os

import numpy as np
import pandas as pd
import ta

import config
from common.io import require_file

_WARMUP_ROWS = 26  # longest indicator window (EMA_26)
_UP_THRESHOLD = 0.005
_DOWN_THRESHOLD = -0.005


def _validate_input(df: pd.DataFrame) -> None:
    required = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required OHLCV columns: {missing}")


def _add_trend_features(df: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    df["SMA_5"] = close.rolling(5, min_periods=5).mean()
    df["SMA_20"] = close.rolling(20, min_periods=20).mean()
    df["EMA_12"] = close.ewm(span=12, adjust=False, min_periods=12).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    return df


def _add_oscillator_features(
    df: pd.DataFrame,
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
) -> pd.DataFrame:
    rsi = ta.momentum.RSIIndicator(close=close, window=14)
    df["RSI_14"] = rsi.rsi()

    rolling_std_20 = close.rolling(20, min_periods=20).std()
    df["BB_width"] = 4 * rolling_std_20 / df["SMA_20"]

    atr = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14)
    df["ATR_14"] = atr.average_true_range()

    low_14 = low.rolling(14, min_periods=14).min()
    high_14 = high.rolling(14, min_periods=14).max()
    hl_range = high_14 - low_14
    df["Stoch_K"] = 100 * (close - low_14) / hl_range.replace(0, np.nan)
    df["Stoch_D"] = df["Stoch_K"].rolling(3, min_periods=3).mean()
    df["Momentum_10"] = close - close.shift(10)
    return df


def _add_volume_features(
    df: pd.DataFrame,
    close: pd.Series,
    volume: pd.Series,
) -> pd.DataFrame:
    obv = ta.volume.OnBalanceVolumeIndicator(close=close, volume=volume)
    df["OBV"] = obv.on_balance_volume()

    vol_mean = volume.rolling(20, min_periods=20).mean()
    vol_std = volume.rolling(20, min_periods=20).std()
    df["Volume_zscore"] = (volume - vol_mean) / (vol_std + 1e-9)
    return df


def _add_return_features(df: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    # close = dividend-adjusted close, so returns are total returns (no artificial drop on ex-dividend days).
    df["daily_return"] = close.pct_change(1)
    df["log_return"] = np.log(close / close.shift(1))
    df["volatility_20"] = df["daily_return"].rolling(20, min_periods=20).std()

    for lag in range(1, 6):
        df[f"daily_return_lag{lag}"] = df["daily_return"].shift(lag)
        df[f"RSI_14_lag{lag}"] = df["RSI_14"].shift(lag)
        df[f"Volume_zscore_lag{lag}"] = df["Volume_zscore"].shift(lag)
    return df


def _add_target(df: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    # Next-day total return (dividend-adjusted close) thresholded into DOWN / NEUTRAL / UP.
    next_return = close.shift(-1) / close - 1
    df["target"] = np.select(
        [next_return > _UP_THRESHOLD, next_return < _DOWN_THRESHOLD],
        ["UP", "DOWN"],
        default="NEUTRAL",
    )
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    _validate_input(df)

    df = df.copy().sort_index()
    if len(df) <= _WARMUP_ROWS + 1:
        return df.iloc[0:0].copy()

    close = df["Close"].astype(float)
    # Returns and the target use the adjusted close; price-level indicators keep the raw close, because
    # back-adjusted levels are rescaled by dividends paid later (a small look-ahead).
    adj_close = df["Adj Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    df = _add_trend_features(df, close)
    df = _add_oscillator_features(df, close, high, low)
    df = _add_volume_features(df, close, volume)
    df = _add_return_features(df, adj_close)
    df = _add_target(df, adj_close)
    # Drop warm-up rows and the last row (no next-day target).
    # Adj Close is an input only, not a stream feature.
    return df.iloc[_WARMUP_ROWS:-1].dropna().drop(columns="Adj Close")


def compute_all_features() -> pd.DataFrame:
    all_path = config.YAHOO_RAW / "all_tickers.csv"
    require_file(all_path, "yahoo_finance.download")
    raw = pd.read_csv(all_path, parse_dates=["Date"])
    raw = raw.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    for ticker, grp in raw.groupby("Ticker", sort=True):
        try:
            ohlcv = grp.set_index("Date")[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
            featured = add_features(ohlcv).reset_index()
            featured["Ticker"] = ticker
            frames.append(featured)
        except Exception as exc:
            print(f"Skipping {ticker}: {exc}")

    if not frames:
        raise RuntimeError("No ticker produced valid features.")

    combined = pd.concat(frames, ignore_index=True)
    # Keep only days with every ticker, so each day is exactly one block of N rows (labels are released per day).
    n_tickers = combined["Ticker"].nunique()
    complete = combined.groupby("Date")["Ticker"].transform("nunique") == n_tickers
    combined = combined[complete]
    combined = combined.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    os.makedirs(config.YAHOO_FEATURES.parent, exist_ok=True)
    combined.to_csv(config.YAHOO_FEATURES, index=False)
    print(f"Saved {len(combined)} rows ({combined['Ticker'].nunique()} tickers) -> {config.YAHOO_FEATURES}")
    return combined


if __name__ == "__main__":
    compute_all_features()
