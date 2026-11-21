import pandas as pd

import config
from common.arff import dataframe_to_arff
from common.io import require_file
from nhts.features import NOMINAL_FEATURES, NOT_IN_ARFF


def build_stream() -> None:
    require_file(config.NHTS_FEATURES, "nhts.features")
    df = pd.read_csv(config.NHTS_FEATURES, low_memory=False)
    # Not features: edition_boundary (marks editions), trip_duration and avg_speed (outcomes of
    # the mode being predicted). Category codes become NOMINAL attributes.
    df = df.drop(columns=NOT_IN_ARFF)
    for col in NOMINAL_FEATURES:
        df[col] = df[col].round().astype("Int64").astype(str)
    dataframe_to_arff(df, "nhts_stream", "mode_target", config.NHTS_ARFF)


if __name__ == "__main__":
    build_stream()
