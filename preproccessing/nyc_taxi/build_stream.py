import pandas as pd

import config
from common.arff import dataframe_to_arff
from common.io import require_file

# Identifiers, the raw count and its leaky delta (trip_count - lag1) are not features.
DROP_COLS = ["timestamp", "zone_id", "trip_count", "delta_trip_count"]


def build_stream() -> None:
    require_file(config.NYC_FEATURES, "nyc_taxi.features")
    df = pd.read_csv(config.NYC_FEATURES, parse_dates=["timestamp"])
    dataframe_to_arff(df.drop(columns=DROP_COLS), "nyc_taxi_stream", "demand_level", config.NYC_ARFF)


if __name__ == "__main__":
    build_stream()
