"""Regression ARFFs for E6: NYC target = trip_count, Yahoo target = next-day daily_return."""
import pandas as pd

import config
from common.arff import write_numeric_arff

# Same causal features as the classification stream (all from hours before t).
NYC_REG_FEATURES = [
    "avg_trip_distance_lag1", "avg_trip_duration_lag1", "avg_fare_amount_lag1", "avg_tip_pct_lag1",
    "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "is_weekend", "is_holiday", "hour_since_midnight",
    "trip_count_lag1", "trip_count_lag2",
    "rolling_mean_4h", "rolling_mean_12h", "rolling_mean_24h",
    "rolling_std_24h", "neighbor_avg_demand_lag1",
]

YAHOO_DROP_COLS = {"Date", "Ticker", "target"}


def build_nyc() -> None:
    df = pd.read_csv(config.NYC_FEATURES)
    df = df.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
    write_numeric_arff(df[NYC_REG_FEATURES + ["trip_count"]], "trip_count", "nyc_taxi_reg", config.NYC_REG_ARFF)


def build_yahoo() -> None:
    df = pd.read_csv(config.YAHOO_FEATURES)
    df["next_return"] = df.groupby("Ticker")["daily_return"].shift(-1)
    feature_cols = [c for c in df.columns if c not in YAHOO_DROP_COLS and c != "next_return"]
    write_numeric_arff(df[feature_cols + ["next_return"]], "next_return", "yahoo_finance_reg", config.YAHOO_REG_ARFF)


if __name__ == "__main__":
    build_nyc()
    build_yahoo()
