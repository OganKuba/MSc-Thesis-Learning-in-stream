import os
from pathlib import Path

import pandas as pd

import config

OUTPUT_COLS = [
    "timestamp", "zone_id", "trip_count",
    "avg_trip_distance", "avg_trip_duration",
    "avg_fare_amount", "avg_tip_pct",
]


def aggregate_file(path: Path) -> pd.DataFrame:
    """Aggregate one monthly TLC file per (zone, hour): demand from all pickups, averages from clean records."""
    df = pd.read_parquet(path, columns=[
        "tpep_pickup_datetime", "tpep_dropoff_datetime",
        "PULocationID", "trip_distance", "fare_amount", "tip_amount", "payment_type",
    ])

    df = df.dropna(subset=["PULocationID"])
    # Stream zones plus their neighbours (needed for neighbor_avg_demand).
    df = df[df["PULocationID"].astype(int).isin(config.NYC_DEMAND_ZONES)]
    # Negative fares are refund/correction rows of trips already recorded.
    df = df[~(df["fare_amount"] < 0)]

    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    df = df.dropna(subset=["tpep_pickup_datetime"])

    # Keep only pickups inside the file's own month (files contain stray timestamps).
    file_year, file_month = map(int, Path(path).stem.split("_")[-1].split("-"))
    df = df[
        (df["tpep_pickup_datetime"].dt.year == file_year)
        & (df["tpep_pickup_datetime"].dt.month == file_month)
    ]
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)

    df["timestamp"] = df["tpep_pickup_datetime"].dt.floor("h")
    df["zone_id"] = df["PULocationID"].astype(int)
    df["trip_duration"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    # Tips are recorded only for card payments (payment_type 1); cash trips would read as 0%.
    df["tip_pct"] = (df["tip_amount"] / df["fare_amount"] * 100).where(df["payment_type"] == 1)

    # Demand counts every pickup; record-quality filters apply only to the trip averages.
    counts = df.groupby(["zone_id", "timestamp"]).size().rename("trip_count")
    clean = df[
        df["trip_distance"].between(0.1, 100)
        & df["fare_amount"].between(1, 500)
        & df["trip_duration"].between(1, 180)
    ]
    averages = clean.groupby(["zone_id", "timestamp"]).agg(
        avg_trip_distance=("trip_distance", "mean"),
        avg_trip_duration=("trip_duration", "mean"),
        avg_fare_amount=("fare_amount", "mean"),
        avg_tip_pct=("tip_pct", "mean"),
    )
    result = pd.concat([counts, averages], axis=1).reset_index()
    return result[OUTPUT_COLS]


def _hour_grid() -> pd.DatetimeIndex:
    """Every local NYC hour in the study period; the non-existent spring-forward hour is skipped."""
    hours = pd.date_range(f"{min(config.NYC_YEARS)}-01-01", f"{max(config.NYC_YEARS)}-12-31 23:00", freq="h")
    local = hours.tz_localize("America/New_York", nonexistent="NaT", ambiguous=True)
    return hours[local.notna()]


def _complete_hours(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (zone, hour): hours without pickups get trip_count = 0 and NaN averages."""
    index = pd.MultiIndex.from_product([config.NYC_DEMAND_ZONES, _hour_grid()], names=["zone_id", "timestamp"])
    df = df.set_index(["zone_id", "timestamp"]).reindex(index).reset_index()
    df["trip_count"] = df["trip_count"].fillna(0)
    # TLC timestamps are naive local times: on the autumn DST day both real 01:00-01:59 hours carry
    # the same label and merge into one row with about twice the demand. They cannot be told apart,
    # so the count is halved (demand per real hour); the trip averages are unaffected.
    ambiguous = _ambiguous_hours(df["timestamp"])
    df.loc[ambiguous, "trip_count"] = (df.loc[ambiguous, "trip_count"] / 2).round()
    df["trip_count"] = df["trip_count"].astype(int)
    return df[OUTPUT_COLS]


def _ambiguous_hours(ts: pd.Series) -> pd.Series:
    """True for naive local hours that occur twice (autumn DST fall-back)."""
    idx = pd.DatetimeIndex(ts)
    single = idx.tz_localize("America/New_York", ambiguous="NaT", nonexistent="NaT")
    either = idx.tz_localize("America/New_York", ambiguous=True, nonexistent="NaT")
    return pd.Series(single.isna() & either.notna(), index=ts.index)


def aggregate_all() -> pd.DataFrame:
    parquet_files = sorted(config.NYC_RAW.glob("yellow_tripdata_*.parquet"))
    combined = pd.concat([aggregate_file(p) for p in parquet_files], ignore_index=True)
    combined = _complete_hours(combined)
    combined = combined.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)

    os.makedirs(config.NYC_AGGREGATED.parent, exist_ok=True)
    combined.to_csv(config.NYC_AGGREGATED, index=False)
    print(f"Saved {len(combined)} rows -> {config.NYC_AGGREGATED}")
    return combined


if __name__ == "__main__":
    aggregate_all()
