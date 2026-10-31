import os
import urllib.request

import config


def download_month(year: int, month: int):
    fname = f"yellow_tripdata_{year}-{month:02d}.parquet"
    dest = config.NYC_RAW / fname
    if dest.exists():
        return dest

    urllib.request.urlretrieve(f"{config.NYC_TLC_BASE_URL}/{fname}", dest)
    print(f"Downloaded {fname} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def download_all() -> None:
    os.makedirs(config.NYC_RAW, exist_ok=True)
    paths = [download_month(y, m) for y in config.NYC_YEARS for m in config.NYC_MONTHS]
    print(f"Total files: {len(paths)}")


if __name__ == "__main__":
    download_all()
