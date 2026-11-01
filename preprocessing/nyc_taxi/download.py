import os
import urllib.request
import zipfile

import config


def download_month(year: int, month: int):
    fname = f"yellow_tripdata_{year}-{month:02d}.parquet"
    dest = config.NYC_RAW / fname
    if dest.exists():
        return dest

    urllib.request.urlretrieve(f"{config.NYC_TLC_BASE_URL}/{fname}", dest)
    print(f"Downloaded {fname} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def download_zone_map() -> None:
    """TLC taxi-zone shapefile, used by nyc_taxi.zones for zone neighbours."""
    if config.NYC_ZONE_SHAPEFILE.exists():
        return
    zone_dir = config.NYC_ZONE_SHAPEFILE.parent.parent
    os.makedirs(zone_dir, exist_ok=True)
    archive = zone_dir / "taxi_zones.zip"
    urllib.request.urlretrieve(config.NYC_ZONE_MAP_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(zone_dir)
    print(f"Downloaded zone map -> {config.NYC_ZONE_SHAPEFILE}")


def download_all() -> None:
    os.makedirs(config.NYC_RAW, exist_ok=True)
    paths = [download_month(y, m) for y in config.NYC_YEARS for m in config.NYC_MONTHS]
    print(f"Total files: {len(paths)}")
    download_zone_map()


if __name__ == "__main__":
    download_all()
