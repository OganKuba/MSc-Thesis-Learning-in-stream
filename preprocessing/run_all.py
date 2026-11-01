"""Offline pipeline (raw files -> CSV -> ARFF). Downloads are separate: python -m <dataset>.download."""
# NYC zones and neighbours are fixed in nyc_taxi/zones.json; rerun `python -m nyc_taxi.zones` only to rebuild it.
import build_regression_arff
from nhts import build_stream as nhts_stream, features as nhts_features, load as nhts_load
from nyc_taxi import aggregate as nyc_aggregate, build_stream as nyc_stream, features as nyc_features
from yahoo_finance import build_stream as yahoo_stream, features as yahoo_features

STEPS = [
    yahoo_features.compute_all_features,
    yahoo_stream.build_stream,
    nyc_aggregate.aggregate_all,
    nyc_features.compute_all_features,
    nyc_stream.build_stream,
    nhts_load.load_all,
    nhts_features.compute_all_features,
    nhts_stream.build_stream,
    build_regression_arff.build_nyc,
    build_regression_arff.build_yahoo,
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"== {step.__module__}.{step.__name__}")
        step()
