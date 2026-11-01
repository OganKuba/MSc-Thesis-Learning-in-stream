import os

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
)

import config
from common.io import require_file

_WARMUP_ROWS = 24  # longest rolling window (24h)

# Forecasting setup: every demand feature uses hours before t only.
_AVG_COLS = ["avg_trip_distance", "avg_trip_duration", "avg_fare_amount", "avg_tip_pct"]
_LAGGED_AVG_COLS = [f"{c}_lag1" for c in _AVG_COLS]

# Rows with NaN in any of these are dropped after warm-up.
_FEATURE_COLS = _LAGGED_AVG_COLS + [
    "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "is_weekend", "is_holiday", "hour_since_midnight",
    "trip_count_lag1", "trip_count_lag2",
    "rolling_mean_4h", "rolling_mean_12h", "rolling_mean_24h",
    "rolling_std_24h", "delta_trip_count",
    "neighbor_avg_demand_lag1",
]

class _MajorUSHolidays(AbstractHolidayCalendar):
    """Ten major U.S. holidays on their actual dates (floating ones computed per year, no observed-day shifts)."""
    rules = [
        Holiday("New Year's Day", month=1, day=1),
        USMartinLutherKingJr,
        USPresidentsDay,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19),
        Holiday("Independence Day", month=7, day=4),
        USLaborDay,
        Holiday("Veterans Day", month=11, day=11),
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25),
    ]


def _is_holiday(dt_series: pd.Series) -> pd.Series:
    days = dt_series.dt.normalize()
    holidays = _MajorUSHolidays().holidays(start=days.min(), end=days.max())
    return days.isin(holidays).astype("int8").to_numpy()


def _validate_input(df: pd.DataFrame) -> None:
    required = {"zone_id", "timestamp", "trip_count"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])  # local NYC time, as in the TLC files
    return df.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)


def _add_lagged_trip_averages(df: pd.DataFrame) -> pd.DataFrame:
    """Trip averages of the previous hour; empty hours carry the zone's last observed values."""
    filled = df.groupby("zone_id")[_AVG_COLS].ffill()
    df[_LAGGED_AVG_COLS] = filled.groupby(df["zone_id"]).shift(1).to_numpy()
    return df.drop(columns=_AVG_COLS)


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df["timestamp"]
    hour = dt.dt.hour
    dow = dt.dt.dayofweek

    df["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    df["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    df["sin_dow"] = np.sin(2 * np.pi * dow / 7)
    df["cos_dow"] = np.cos(2 * np.pi * dow / 7)
    df["is_weekend"] = (dow >= 5).astype("int8")
    df["is_holiday"] = _is_holiday(dt)
    df["hour_since_midnight"] = hour.astype("float32")  # rows are whole hours
    return df


def _add_demand_history_features(df: pd.DataFrame, grp) -> pd.DataFrame:
    # All history features use shift(1) so the current hour never leaks in.
    df["trip_count_lag1"] = grp.shift(1)
    df["trip_count_lag2"] = grp.shift(2)

    df["rolling_mean_4h"] = grp.transform(
        lambda s: s.shift(1).rolling(4, min_periods=4).mean()
    )
    df["rolling_mean_12h"] = grp.transform(
        lambda s: s.shift(1).rolling(12, min_periods=12).mean()
    )
    df["rolling_mean_24h"] = grp.transform(
        lambda s: s.shift(1).rolling(24, min_periods=24).mean()
    )
    df["rolling_std_24h"] = grp.transform(
        lambda s: s.shift(1).rolling(24, min_periods=24).std()
    )
    df["delta_trip_count"] = df["trip_count"] - df["trip_count_lag1"]
    return df


def _neighbor_demand(df: pd.DataFrame) -> pd.DataFrame:
    """Mean trip_count of each stream zone's touching zones in the previous hour (no pickups = 0)."""
    pivot = df.pivot_table(index="timestamp", columns="zone_id", values="trip_count", aggfunc="sum")
    pivot = pivot.reindex(columns=config.NYC_DEMAND_ZONES).fillna(0.0)
    neighbor = pd.DataFrame(
        {z: pivot[config.ZONE_NEIGHBORS[z]].mean(axis=1) for z in config.NYC_ZONES},
        index=pivot.index,
    ).shift(1)  # hours are a complete grid, so one row = one hour
    long = neighbor.rename_axis(columns="zone_id").stack().rename("neighbor_avg_demand_lag1").reset_index()
    long["zone_id"] = long["zone_id"].astype(int)
    return long


def _add_target(df: pd.DataFrame, grp) -> pd.DataFrame:
    # HIGH when demand exceeds the zone's expanding median of past hours.
    expanding_median = grp.transform(lambda s: s.shift(1).expanding().median())
    df["demand_level"] = np.where(
        df["trip_count"] > expanding_median, "HIGH", "LOW"
    )
    return df


def _drop_warmup_rows(df: pd.DataFrame) -> pd.DataFrame:
    df["_row_num"] = df.groupby("zone_id").cumcount()
    return df[df["_row_num"] >= _WARMUP_ROWS].drop(columns=["_row_num"])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    _validate_input(df)

    df = _prepare_frame(df)
    # Neighbour demand uses all aggregated zones; the stream keeps only NYC_ZONES.
    neighbor_demand = _neighbor_demand(df)
    df = df[df["zone_id"].isin(config.NYC_ZONES)].reset_index(drop=True)
    df = _add_lagged_trip_averages(df)
    df = _add_time_features(df)

    # grp is bound to the pre-merge frame; the left merge keeps row order, so indices still align.
    grp = df.groupby("zone_id")["trip_count"]
    df = _add_demand_history_features(df, grp)
    df = df.merge(neighbor_demand, on=["timestamp", "zone_id"], how="left")
    df = _add_target(df, grp)
    df = _drop_warmup_rows(df)
    df = df.dropna(subset=_FEATURE_COLS)
    return df.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)


def compute_all_features() -> pd.DataFrame:
    require_file(config.NYC_AGGREGATED, "nyc_taxi.aggregate")
    raw = pd.read_csv(config.NYC_AGGREGATED, parse_dates=["timestamp"])
    featured = add_features(raw)

    os.makedirs(config.NYC_FEATURES.parent, exist_ok=True)
    featured.to_csv(config.NYC_FEATURES, index=False)
    print(f"Saved {len(featured)} rows -> {config.NYC_FEATURES}")
    return featured


if __name__ == "__main__":
    compute_all_features()
