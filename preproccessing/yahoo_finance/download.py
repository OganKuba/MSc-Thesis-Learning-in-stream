import os
import time

import pandas as pd
import yfinance as yf

import config


def download_ticker(ticker: str) -> pd.DataFrame:
    df = yf.download(
        ticker,
        start=config.YAHOO_START_DATE,
        end=config.YAHOO_END_DATE,
        interval=config.YAHOO_INTERVAL,
        auto_adjust=False,
        progress=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    df = df.sort_index()
    df["Ticker"] = ticker
    return df


def download_all() -> None:
    os.makedirs(config.YAHOO_RAW, exist_ok=True)
    frames = []
    for ticker in config.YAHOO_TICKERS:
        df = download_ticker(ticker).reset_index()
        df.to_csv(config.YAHOO_RAW / f"{ticker}.csv", index=False)
        frames.append(df)
        print(f"{ticker}: {len(df)} rows")
        time.sleep(0.5)  # be polite to the Yahoo API

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(config.YAHOO_RAW / "all_tickers.csv", index=False)
    print(f"Saved {len(all_df)} rows for {len(frames)} tickers")


if __name__ == "__main__":
    download_all()
