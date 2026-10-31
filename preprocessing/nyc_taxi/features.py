import os

import numpy as np
import pandas as pd

import config
from common.io import require_file

_WARMUP_ROWS = 24  # longest rolling window (24h)

# Rows with NaN in any of these are dropped after warm-up.
_FEATURE_COLS = [
    "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "is_weekend", "is_holiday", "hour_since_midnight",
    "trip_count_lag1", "trip_count_lag2",
    "rolling_mean_4h", "rolling_mean_12h", "rolling_mean_24h",
    "rolling_std_24h", "delta_trip_count",
    "zone_type", "neighbor_avg_demand",
]

_US_HOLIDAYS = frozenset([
    (1, 1),   # New Year's Day
    (1, 15),  # MLK Day (approx.)
    (2, 19),  # Presidents Day (approx.)
    (5, 27),  # Memorial Day (approx.)
    (6, 19),  # Juneteenth
    (7, 4),   # Independence Day
    (9, 2),   # Labor Day (approx.)
    (11, 11), # Veterans Day
    (11, 28), # Thanksgiving (approx.)
    (12, 25), # Christmas
])


def _is_holiday(dt_series: pd.Series) -> pd.Series:
    return pd.array(
        [int((m, d) in _US_HOLIDAYS)
         for m, d in zip(dt_series.dt.month, dt_series.dt.day)],
        dtype="int8",
    )


def _validate_input(df: pd.DataFrame) -> None:
    required = {"zone_id", "timestamp", "trip_count"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def _prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)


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
    df["hour_since_midnight"] = (hour + dt.dt.minute / 60).astype("float32")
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


def _neighbor_average_pivot(pivot: pd.DataFrame) -> pd.DataFrame:
    def _neighbor_avg(row: pd.Series) -> pd.Series:
        result = {}
        for zone in pivot.columns:
            neighbors = config.ZONE_NEIGHBORS.get(int(zone), [])
            avail = [n for n in neighbors if n in pivot.columns]
            result[zone] = row[avail].mean() if avail else float("nan")
        return pd.Series(result)

    return pivot.apply(_neighbor_avg, axis=1)


def _add_zone_features(df: pd.DataFrame) -> pd.DataFrame:
    df["zone_type"] = df["zone_id"].map(config.ZONE_TYPE).astype("int8")

    pivot = df.pivot_table(
        index="timestamp", columns="zone_id", values="trip_count", aggfunc="sum"
    )
    neighbor_pivot = _neighbor_average_pivot(pivot)
    neighbor_long = (
        neighbor_pivot.reset_index()
        .melt(id_vars="timestamp", var_name="zone_id", value_name="neighbor_avg_demand")
    )
    neighbor_long["zone_id"] = neighbor_long["zone_id"].astype(int)
    df = df.merge(neighbor_long, on=["timestamp", "zone_id"], how="left")
    return df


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
    df = _add_time_features(df)

    # grp is bound to the pre-merge frame; the left merge keeps row order, so indices still align.
    grp = df.groupby("zone_id")["trip_count"]
    df = _add_demand_history_features(df, grp)
    df = _add_zone_features(df)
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
