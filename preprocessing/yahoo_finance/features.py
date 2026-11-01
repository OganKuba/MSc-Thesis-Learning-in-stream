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


# All features are scale-free (ratios, percentages, oscillators), so they are comparable across
# tickers and do not trend with the price level.
FEATURE_COLS = [
    # candle
    "gap", "hl_range", "close_location",
    # trend: distance of the close from its moving averages
    "SMA_5_dist", "SMA_20_dist", "EMA_12_dist", "EMA_26_dist", "MACD_pct",
    # oscillators / volatility
    "RSI_14", "BB_width", "ATR_pct", "Stoch_K", "Stoch_D", "Momentum_10_pct",
    # volume
    "OBV_flow_20", "Volume_zscore",
    # returns
    "daily_return", "volatility_20",
] + [f"{name}_lag{lag}" for lag in range(1, 6) for name in ("daily_return", "RSI_14", "Volume_zscore")]


def _add_candle_features(df, open_, high, low, close):
    df["gap"] = open_ / close.shift(1) - 1
    df["hl_range"] = (high - low) / close
    # Where the close sits in the day's range (0 = low, 1 = high); 0.5 when high == low.
    span = (high - low).replace(0, np.nan)
    df["close_location"] = ((close - low) / span).fillna(0.5)
    return df


def _add_trend_features(df, close):
    sma_5 = close.rolling(5, min_periods=5).mean()
    sma_20 = close.rolling(20, min_periods=20).mean()
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["SMA_5_dist"] = close / sma_5 - 1
    df["SMA_20_dist"] = close / sma_20 - 1
    df["EMA_12_dist"] = close / ema_12 - 1
    df["EMA_26_dist"] = close / ema_26 - 1
    df["MACD_pct"] = (ema_12 - ema_26) / close
    return df


def _add_oscillator_features(df, close, high, low):
    df["RSI_14"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()

    sma_20 = close.rolling(20, min_periods=20).mean()
    df["BB_width"] = 4 * close.rolling(20, min_periods=20).std() / sma_20

    atr = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()
    df["ATR_pct"] = atr / close

    low_14 = low.rolling(14, min_periods=14).min()
    high_14 = high.rolling(14, min_periods=14).max()
    df["Stoch_K"] = 100 * (close - low_14) / (high_14 - low_14).replace(0, np.nan)
    df["Stoch_D"] = df["Stoch_K"].rolling(3, min_periods=3).mean()
    df["Momentum_10_pct"] = close / close.shift(10) - 1
    return df


def _add_volume_features(df, close, volume):
    vol_mean = volume.rolling(20, min_periods=20).mean()
    vol_std = volume.rolling(20, min_periods=20).std()
    # Net signed volume over 20 days relative to the average daily volume (OBV without its cumulative trend).
    obv = ta.volume.OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
    df["OBV_flow_20"] = (obv - obv.shift(20)) / (20 * vol_mean)
    df["Volume_zscore"] = (volume - vol_mean) / (vol_std + 1e-9)
    return df


def _add_return_features(df, close):
    # close = dividend-adjusted close, so returns are total returns (no artificial drop on ex-dividend days).
    df["daily_return"] = close.pct_change(1)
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

    open_ = df["Open"].astype(float)
    close = df["Close"].astype(float)
    # Returns and the target use the adjusted close; price-level indicators keep the raw close, because
    # back-adjusted levels are rescaled by dividends paid later (a small look-ahead).
    adj_close = df["Adj Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    df = _add_candle_features(df, open_, high, low, close)
    df = _add_trend_features(df, close)
    df = _add_oscillator_features(df, close, high, low)
    df = _add_volume_features(df, close, volume)
    df = _add_return_features(df, adj_close)
    df = _add_target(df, adj_close)
    # Drop warm-up rows and the last row (no next-day target); raw OHLCV are inputs only.
    return df.iloc[_WARMUP_ROWS:-1][FEATURE_COLS + ["target"]].dropna()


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
