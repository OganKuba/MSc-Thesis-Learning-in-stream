"""Select the stream zones and their geographic neighbours; writes nyc_taxi/zones.json (read by config.py)."""
import json

import pandas as pd
import shapefile
from shapely.geometry import shape
from shapely.strtree import STRtree

import config

N_ZONES = 20
SELECTION_MONTHS = ["2022-01", "2022-02", "2022-03"]  # only the start of the stream, to avoid look-ahead
UNKNOWN_ZONES = {264, 265}  # TLC "Unknown" / "Outside of NYC"
TOUCH_TOLERANCE_FT = 1.0  # shapefile is in feet; absorbs tiny digitising gaps between borders


def select_zones() -> list[int]:
    """Top-N pickup zones by yellow-taxi trips in SELECTION_MONTHS."""
    counts = pd.Series(dtype=float)
    for month in SELECTION_MONTHS:
        year, mon = map(int, month.split("-"))
        df = pd.read_parquet(config.NYC_RAW / f"yellow_tripdata_{month}.parquet",
                             columns=["tpep_pickup_datetime", "PULocationID"])
        ts = df["tpep_pickup_datetime"]
        df = df[(ts.dt.year == year) & (ts.dt.month == mon)]
        counts = counts.add(df["PULocationID"].value_counts(), fill_value=0)
    counts = counts.drop(list(UNKNOWN_ZONES), errors="ignore")
    return [int(z) for z in counts.sort_values(ascending=False, kind="mergesort").index[:N_ZONES]]


def read_zone_map() -> tuple[dict[int, object], dict[int, dict]]:
    reader = shapefile.Reader(str(config.NYC_ZONE_SHAPEFILE))
    geoms, info = {}, {}
    for rec, shp in zip(reader.records(), reader.shapes()):
        zid = int(rec["LocationID"])
        geom = shape(shp.__geo_interface__)
        geoms[zid] = geom if zid not in geoms else geoms[zid].union(geom)
        info[zid] = {"zone": rec["zone"], "borough": rec["borough"]}
    return geoms, info


def neighbours(zone_ids: list[int], geoms: dict[int, object]) -> dict[int, list[int]]:
    """Zones whose polygons touch (any zone on the full map, not only the selected ones)."""
    ids = sorted(geoms)
    tree = STRtree([geoms[i] for i in ids])
    result = {}
    for z in zone_ids:
        probe = geoms[z].buffer(TOUCH_TOLERANCE_FT)
        hits = tree.query(probe, predicate="intersects")
        result[z] = sorted(ids[h] for h in hits if ids[h] != z)
    return result


def main() -> None:
    zone_ids = select_zones()
    geoms, info = read_zone_map()
    adj = neighbours(zone_ids, geoms)
    payload = {
        "selection_months": SELECTION_MONTHS,
        "zones": [{"id": z, **info[z]} for z in zone_ids],
        "neighbors": {str(z): adj[z] for z in zone_ids},
    }
    with open(config.NYC_ZONES_FILE, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    for z in zone_ids:
        names = ", ".join(info[n]["zone"] for n in adj[z])
        print(f"{z:>3} {info[z]['zone']:<30} -> {names}")
    print(f"Saved {len(zone_ids)} zones -> {config.NYC_ZONES_FILE}")


if __name__ == "__main__":
    main()
