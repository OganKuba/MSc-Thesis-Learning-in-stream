"""Build regression ARFFs (numeric target) for the E6 regression experiment.

Two real-world streams are re-cast from their existing classification pipelines to a
continuous target, keeping the same leakage-safe chronological order:

  * NYCTaxi-Reg  : target = trip_count (current per-zone demand). Features are the
                   causal (shift(1)) lag/rolling/calendar columns. The leaky
                   delta_trip_count (= trip_count - trip_count_lag1) and the old
                   nominal demand_level target are dropped.
  * Yahoo-Reg    : target = next_return (= next-day daily_return, per Ticker), the
                   continuous quantity the DOWN/NEUTRAL/UP class was thresholded from.
                   Same feature set as the classification ARFF; Date/Ticker/target dropped.

Run from the preproccessing/ directory:  python build_regression_arff.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

NYC_REGRESSION_FEATURES = [
    "sin_hour", "cos_hour", "sin_dow", "cos_dow",
    "is_weekend", "is_holiday", "hour_since_midnight",
    "trip_count_lag1", "trip_count_lag2",
    "rolling_mean_4h", "rolling_mean_12h", "rolling_mean_24h",
    "rolling_std_24h", "zone_type", "neighbor_avg_demand",
]

YAHOO_REGRESSION_DROP_COLS = {"Date", "Ticker", "target"}


def write_numeric_arff(
    df: pd.DataFrame,
    target: str,
    relation: str,
    path: str,
) -> None:
    feature_cols = [c for c in df.columns if c != target]
    ordered_cols = feature_cols + [target]
    df = df.dropna(subset=ordered_cols).reset_index(drop=True)

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        f.write(f"@RELATION {relation}\n\n")

        for col in feature_cols:
            f.write(f"@ATTRIBUTE {col} NUMERIC\n")
        f.write(f"@ATTRIBUTE {target} NUMERIC\n\n@DATA\n")

        vals = df[ordered_cols].to_numpy(dtype=float)
        for row in vals:
            f.write(",".join(repr(float(x)) for x in row) + "\n")

    print(f"[ok] {relation}: {len(df):,} rows, {len(feature_cols)} features -> {path}")


def build_nyc() -> None:
    src = os.path.join(HERE, "nyc_taxi/data/processed/nyc_taxi_features.csv")
    out = os.path.join(HERE, "nyc_taxi/data/arff/nyc_taxi_reg.arff")
    df = pd.read_csv(src)
    df = df.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
    write_numeric_arff(
        df[NYC_REGRESSION_FEATURES + ["trip_count"]],
        "trip_count",
        "nyc_taxi_reg",
        out,
    )


def build_yahoo() -> None:
    src = os.path.join(HERE, "yahoo_finance/data/processed/yahoo_features.csv")
    out = os.path.join(HERE, "yahoo_finance/data/arff/yahoo_finance_reg.arff")
    df = pd.read_csv(src)
    df["next_return"] = df.groupby("Ticker")["daily_return"].shift(-1)
    feature_cols = [
        c for c in df.columns
        if c not in YAHOO_REGRESSION_DROP_COLS and c != "next_return"
    ]
    write_numeric_arff(
        df[feature_cols + ["next_return"]],
        "next_return",
        "yahoo_finance_reg",
        out,
    )


if __name__ == "__main__":
    build_nyc()
    build_yahoo()
