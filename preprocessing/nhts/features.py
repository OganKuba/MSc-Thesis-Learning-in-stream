import os

import numpy as np
import pandas as pd

import config
from common.io import require_file

_AGE_BINS = [-1, 17, 34, 54, 64, 120]
_AGE_LABELS = [0, 1, 2, 3, 4]

_MISSING_CODES = [-1, -7, -8, -9]
# For these person questions -1 is "appropriate skip" (asked only of older respondents, i.e. children),
# a real answer rather than a missing value: not a worker, not a driver, no education level yet.
_SKIP_CODE = -1
_SKIP_IS_ANSWER = {"worker", "driver", "educ"}

# Raw columns parsed as numbers; NHTS missing codes become NaN.
_NUMERIC_COLS = [
    "trpmiles", "trvlcmin", "numontrp", "whyto", "trippurp", "strttime", "travday",
    "r_age", "worker", "driver", "educ", "hhsize", "hhvehcnt", "urbrur", "wrkcount",
]

# WHYTO code -> purpose bucket (1..9).
_WHYTO_BUCKET = {
    1: 1, 2: 2, 3: 2, 4: 2, 5: 6,
    6: 7, 7: 9, 8: 3, 9: 3, 10: 3,
    11: 4, 12: 4, 13: 5, 14: 4, 15: 6,
    16: 6, 17: 6, 18: 8, 19: 6, 97: 9,
}

_NUMERIC_FEATURES = [
    "trip_distance", "trip_duration", "num_persons", "trip_purpose",
    "departure_hour", "day_of_week", "hh_size", "hh_vehicles",
    "hh_workers", "avg_speed", "urban_x_vehicles",
]
_CATEGORICAL_FEATURES = ["age_group", "worker", "driver", "education", "urban_rural"]

OUTPUT_COLS = [
    "trip_distance", "trip_duration", "num_persons", "trip_purpose",
    "departure_hour", "day_of_week", "age_group", "worker", "driver",
    "education", "hh_size", "hh_vehicles", "urban_rural", "hh_workers",
    "avg_speed", "urban_x_vehicles", "edition_boundary",
    "mode_target",
]


def _binary(series: pd.Series) -> pd.Series:
    """1 if code == 1 else 0, NaN preserved."""
    return series.eq(1).astype("Int8").mask(series.isna())


def _clean_numeric_columns(df):
    for col in _NUMERIC_COLS:
        s = pd.to_numeric(df[col], errors="coerce")
        missing = [c for c in _MISSING_CODES if not (col in _SKIP_IS_ANSWER and c == _SKIP_CODE)]
        df[col] = s.mask(s.isin(missing))
    return df


def _add_target(df):
    df["trptrans"] = pd.to_numeric(df["trptrans"], errors="coerce")
    # Mode codes differ between editions, so the class is looked up per edition.
    edition = pd.to_numeric(df["edition_year"], errors="coerce")
    df["mode_target"] = pd.Series(pd.NA, index=df.index, dtype="object")
    for ed in config.NHTS_EDITIONS:
        rows = edition == ed
        df.loc[rows, "mode_target"] = df.loc[rows, "trptrans"].map(config.nhts_mode_map(ed))
    return df.dropna(subset=["mode_target"])


def _add_trip_features(df):
    df["trip_distance"] = df["trpmiles"].clip(0, 200)
    df["trip_duration"] = df["trvlcmin"].clip(0, 300)
    df["num_persons"] = df["numontrp"].clip(1, 20)
    # WHYTO bucket; falls back to TRIPPURP when it is a valid code 1..10.
    trippurp = df["trippurp"]
    df["trip_purpose"] = df["whyto"].map(_WHYTO_BUCKET).fillna(
        trippurp.where((trippurp >= 1) & (trippurp <= 10))
    )
    df["departure_hour"] = (df["strttime"] // 100).clip(0, 23)
    df["day_of_week"] = df["travday"]
    return df


def _add_person_features(df):
    age = df["r_age"].clip(0, 120)
    df["age_group"] = pd.cut(age, bins=_AGE_BINS, labels=_AGE_LABELS, right=True).astype("Int16")
    df["worker"] = _binary(df["worker"])  # skip code -1 -> 0
    df["driver"] = _binary(df["driver"])  # skip code -1 -> 0
    # 0 = not applicable (child), 1..5 = education level on the 2009/2017 scale (2022 recoded from 1..8).
    educ = df["educ"]
    is_2022 = pd.to_numeric(df["edition_year"], errors="coerce").eq(2022)
    educ = educ.where(~is_2022 | ~educ.isin(config.NHTS_EDUC_2022_TO_COMMON.keys()),
                      educ.map(config.NHTS_EDUC_2022_TO_COMMON))
    df["education"] = educ.clip(1, 5).where(educ != _SKIP_CODE, 0)
    return df


def _add_household_features(df):
    df["hh_size"] = df["hhsize"].clip(1, 20)
    df["hh_vehicles"] = df["hhvehcnt"].clip(0, 20)
    df["urban_rural"] = _binary(df["urbrur"])
    df["hh_workers"] = df["wrkcount"].clip(0, 20)
    return df


def _add_derived_features(df):
    with np.errstate(divide="ignore", invalid="ignore"):
        df["avg_speed"] = np.where(
            df["trip_duration"] > 0,
            df["trip_distance"] / (df["trip_duration"] / 60.0),
            0.0,
        )
    df["urban_x_vehicles"] = df["urban_rural"].astype(float) * df["hh_vehicles"].astype(float)
    return df


def _impute(df):
    """Median for numeric features, mode for categorical ones."""
    for col in _NUMERIC_FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in _CATEGORICAL_FEATURES:
        if df[col].isna().any():
            mode_val = df[col].mode()
            if len(mode_val) > 0:
                df[col] = df[col].fillna(mode_val.iloc[0])
    return df


def _sort_chronologically(df):
    return df.sort_values(["edition_year", "tdaydate", "strttime"], kind="mergesort").reset_index(drop=True)


def _add_edition_boundary(df):
    """1 on the first row of each new NHTS edition."""
    ed = pd.to_numeric(df["edition_year"], errors="coerce")
    df["edition_boundary"] = ((ed != ed.shift(1)) & ed.shift(1).notna()).astype("Int8")
    return df


def add_features(df):
    df = df.copy()
    df = _clean_numeric_columns(df)
    df = _add_target(df)
    df = _add_trip_features(df)
    df = _add_person_features(df)
    df = _add_household_features(df)
    df = _add_derived_features(df)
    df = _impute(df)
    df = _sort_chronologically(df)
    df = _add_edition_boundary(df)
    return df[OUTPUT_COLS].copy()


def compute_all_features() -> pd.DataFrame:
    require_file(config.NHTS_JOINED, "nhts.load")
    raw = pd.read_csv(config.NHTS_JOINED, low_memory=False)
    featured = add_features(raw)

    os.makedirs(config.NHTS_FEATURES.parent, exist_ok=True)
    featured.to_csv(config.NHTS_FEATURES, index=False)
    print(f"Saved {len(featured)} rows -> {config.NHTS_FEATURES}")
    return featured


if __name__ == "__main__":
    compute_all_features()
