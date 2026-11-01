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
    """Filter one monthly TLC file and aggregate trips per (zone, hour)."""
    df = pd.read_parquet(path, columns=[
        "tpep_pickup_datetime", "tpep_dropoff_datetime",
        "PULocationID", "trip_distance", "fare_amount", "tip_amount",
    ])

    df = df.dropna(subset=["PULocationID"])
    df = df[df["trip_distance"].between(0.1, 100)]
    df = df[df["fare_amount"].between(1, 500)]
    # Stream zones plus their neighbours (needed for neighbor_avg_demand).
    df = df[df["PULocationID"].astype(int).isin(config.NYC_DEMAND_ZONES)]
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)

    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"], errors="coerce")
    df = df.dropna(subset=["tpep_pickup_datetime", "tpep_dropoff_datetime"])

    df["trip_duration"] = (
        df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60.0
    df = df[df["trip_duration"].between(1, 180)]

    # Keep only pickups inside the file's own month (files contain stray timestamps).
    file_year, file_month = map(int, Path(path).stem.split("_")[-1].split("-"))
    df = df[
        (df["tpep_pickup_datetime"].dt.year == file_year)
        & (df["tpep_pickup_datetime"].dt.month == file_month)
    ]
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)

    df["timestamp"] = df["tpep_pickup_datetime"].dt.floor("h")
    df["tip_pct"] = df["tip_amount"] / df["fare_amount"] * 100
    df["zone_id"] = df["PULocationID"].astype(int)

    result = df.groupby(["zone_id", "timestamp"]).agg(
        trip_count=("zone_id", "size"),
        avg_trip_distance=("trip_distance", "mean"),
        avg_trip_duration=("trip_duration", "mean"),
        avg_fare_amount=("fare_amount", "mean"),
        avg_tip_pct=("tip_pct", "mean"),
    ).reset_index()
    return result[OUTPUT_COLS]


def aggregate_all() -> pd.DataFrame:
    parquet_files = sorted(config.NYC_RAW.glob("yellow_tripdata_*.parquet"))
    combined = pd.concat([aggregate_file(p) for p in parquet_files], ignore_index=True)
    combined = combined.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)

    os.makedirs(config.NYC_AGGREGATED.parent, exist_ok=True)
    combined.to_csv(config.NYC_AGGREGATED, index=False)
    print(f"Saved {len(combined)} rows -> {config.NYC_AGGREGATED}")
    return combined


if __name__ == "__main__":
    aggregate_all()
