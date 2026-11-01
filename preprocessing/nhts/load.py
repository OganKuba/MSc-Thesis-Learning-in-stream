import os

import pandas as pd

import config

TRIP_COLS = ["trpmiles", "trvlcmin", "numontrp", "whytrp1s",
             "strttime", "tdaydate", "trptrans", "travday"]
PERSON_COLS = ["r_age", "worker", "driver", "educ"]
HH_COLS = ["hhsize", "hhvehcnt", "urbrur", "wrkcount"]

TRIP_KEYS = ["houseid", "personid"]
HH_KEY = "houseid"
SORT_COLS = ["tdaydate"]  # year+month only; final order is set in nhts.features

FILE_NAMES = {
    2009: {"trip": "DAYV2PUB.csv", "person": "PERV2PUB.csv", "hh": "HHV2PUB.csv"},
    2017: {"trip": "trippub.csv", "person": "perpub.csv", "hh": "hhpub.csv"},
    2022: {"trip": "tripv2pub.csv", "person": "perv2pub.csv", "hh": "hhv2pub.csv"},
}

# 2009 also has a derived trip time under another name.
RENAME = {2009: {"trvl_min": "trvlcmin"}}


def _find(edition_dir, filename):
    """Case-insensitive file lookup."""
    for p in edition_dir.iterdir():
        if p.is_file() and p.name.lower() == filename.lower():
            return p
    raise FileNotFoundError(f"{filename} not found in {edition_dir}")


def _read(path, edition):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.lower()
    df = df.rename(columns=RENAME.get(edition, {}))
    # Renaming can collide with an existing column (2009 has trvlcmin and trvl_min); keep the first.
    return df.loc[:, ~df.columns.duplicated()]


def _select(df, wanted, keys):
    return df[[c for c in keys + wanted if c in df.columns]].copy()


def load_edition(edition):
    edition_dir = config.NHTS_RAW / str(edition)
    files = FILE_NAMES[edition]

    trips = _read(_find(edition_dir, files["trip"]), edition)
    persons = _read(_find(edition_dir, files["person"]), edition)
    hh = _read(_find(edition_dir, files["hh"]), edition)

    trips["trptrans"] = pd.to_numeric(trips["trptrans"], errors="coerce")
    trips = trips[trips["trptrans"].isin(config.nhts_mode_map(edition).keys())]

    trips = _select(trips, TRIP_COLS, TRIP_KEYS)
    persons = _select(persons, PERSON_COLS, TRIP_KEYS)
    hh = _select(hh, HH_COLS, [HH_KEY])

    trips = trips.merge(persons, on=TRIP_KEYS, how="left")
    trips = trips.merge(hh, on=HH_KEY, how="left")

    trips["edition_year"] = edition
    trips = trips.sort_values(SORT_COLS, kind="mergesort").reset_index(drop=True)
    print(f"{edition}: {len(trips)} rows after filter")
    return trips


def load_all() -> pd.DataFrame:
    frames = [load_edition(ed) for ed in sorted(config.NHTS_EDITIONS)]
    combined = pd.concat(frames, ignore_index=True, sort=False)

    os.makedirs(config.NHTS_JOINED.parent, exist_ok=True)
    combined.to_csv(config.NHTS_JOINED, index=False)
    print(f"Saved {len(combined)} rows -> {config.NHTS_JOINED}")
    return combined


if __name__ == "__main__":
    load_all()
