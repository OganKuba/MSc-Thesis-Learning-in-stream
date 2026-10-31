import pandas as pd

import config
from common.arff import dataframe_to_arff
from common.io import require_file


def build_stream() -> None:
    require_file(config.NHTS_FEATURES, "nhts.features")
    df = pd.read_csv(config.NHTS_FEATURES, low_memory=False)
    # edition_boundary only marks where editions change; it is not a feature.
    dataframe_to_arff(df.drop(columns=["edition_boundary"]), "nhts_stream", "mode_target", config.NHTS_ARFF)


if __name__ == "__main__":
    build_stream()
