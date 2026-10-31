import pandas as pd

import config
from common.arff import dataframe_to_arff
from common.io import require_file

ID_COLS = ["Date", "Ticker"]  # identifiers, not features


def build_stream() -> None:
    require_file(config.YAHOO_FEATURES, "yahoo_finance.features")
    df = pd.read_csv(config.YAHOO_FEATURES, parse_dates=["Date"])
    dataframe_to_arff(df.drop(columns=ID_COLS), "yahoo_finance_stream", "target", config.YAHOO_ARFF)


if __name__ == "__main__":
    build_stream()
