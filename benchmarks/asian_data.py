"""Pin unadjusted Binance Vision archives for the non-commercial desk study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
import io
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results/asian-desk-v1"
BASE = "https://data.binance.vision/data/"
MARKETS = ("BTC", "ETH")
START = date(2023, 8, 1)
DAY = timedelta(days=1)
PERIODS = {"dev": (date(2023, 9, 4), date(2024, 11, 25)),
           "test": (date(2025, 1, 6), date(2026, 11, 2))}


def mondays(period):
    first, last = PERIODS[period]
    return [first + i * DAY for i in range(0, (last - first).days + 1, 7)]


def spot_key(asset, month, bar):
    return f"spot/monthly/klines/{asset}USDT/{bar}/{asset}USDT-{bar}-{month}.zip"


def index_key(asset, entry):
    symbol = asset + "BVOLUSDT"
    return f"option/daily/BVOLIndex/{symbol}/{symbol}-BVOLIndex-{entry - 3 * DAY}.zip"


def months(end):
    return sorted({str(START + i * DAY)[:7] for i in range((end - START).days + 1)})


def archives():
    for asset in MARKETS:
        for month in months(PERIODS["test"][1] + 28 * DAY):
            for bar in ("1h", "15m"):
                yield spot_key(asset, month, bar)
        for period in PERIODS:
            for entry in mondays(period):
                yield index_key(asset, entry)


def download(cache, key):
    target = cache / Path(key).name
    stamp = target.with_suffix(".date")
    if not target.exists() or not stamp.exists():
        for attempt in range(5):
            try:
                request = Request(BASE + key, headers={"User-Agent": "asian-put-research/1"})
                with urlopen(request, timeout=30) as response:
                    modified = parsedate_to_datetime(response.headers["Last-Modified"])
                    data = response.read()
                with ZipFile(io.BytesIO(data)) as z:
                    if z.testzip() is not None:
                        raise ValueError(f"Bad CRC in {key}")
                target.write_bytes(data)
                stamp.write_text(modified.isoformat())
                break
            except (OSError, URLError) as exc:
                if isinstance(exc, HTTPError) and exc.code == 404 and key.startswith("option/"):
                    return key, "missing", "-"
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    return key, sha256(target.read_bytes()).hexdigest(), stamp.read_text()


def fetch(cache, manifest):
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(lambda k: download(cache, k), archives()))
    if manifest.exists():
        if records != read_manifest(manifest):
            raise ValueError("Download changed. Do not overwrite the pinned inputs.")
    else:
        with manifest.open("x", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(records)


def read_manifest(path):
    with path.open() as f:
        return [tuple(row) for row in csv.reader(f)]


def checked(cache, key, pins):
    digest, modified = pins[key]
    if digest == "missing":
        return None
    data = (cache / Path(key).name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed archive {key}")
    with ZipFile(io.BytesIO(data)) as z:
        name, = z.namelist()
        return z.read(name).decode("ascii").splitlines()


def millis(value):
    # Spot switched from ms to microseconds in 2025.
    n = int(value)
    return n // 1000 if n >= 10**15 else n


def midnight(day):
    return (day - date(1970, 1, 1)).days * 86400000


def inputs(cache, period, asset, manifest=ROOT / "archives.csv"):
    pins = {k: (h, t) for k, h, t in read_manifest(manifest)}
    end = PERIODS[period][1] + 28 * DAY
    prices = []
    for month in months(end):
        bars = []
        for bar in ("1h", "15m"):
            rows = csv.reader(checked(cache, spot_key(asset, month, bar), pins))
            bars.append([(millis(r[0]), float(r[1])) for r in rows if millis(r[0]) % 3600000 == 0])
        if bars[0] != bars[1]:
            raise ValueError(f"Disagreeing spot opens {asset} {month}")
        prices.extend(bars[0])
    for i, (t, price) in enumerate(prices):
        if t != midnight(START) + i * 3600000 or not 0 < price < np.inf:
            raise ValueError(f"Missing or invalid print {asset} {i}")
    if len(prices) < (end - START).days * 24 + 2:
        raise ValueError("Incomplete final day")
    index = {}
    for entry in mondays(period):
        key = index_key(asset, entry)
        lines = checked(cache, key, pins)
        if lines is None:
            continue
        if datetime.fromisoformat(pins[key][1]).timestamp() >= midnight(entry) / 1000:
            continue
        row = dict(zip(lines[0].split(","), lines[-1].split(",")))
        tick = millis(row["calc_time"])
        value = float(row["index_value"]) / 100
        if not (midnight(entry - 3 * DAY) <= tick < midnight(entry - 2 * DAY)
                and row["symbol"] == asset + "BVOLUSDT" and 0 < value < np.inf):
            raise ValueError(f"Invalid index record {key}")
        index[entry] = value
    return np.array([p for _, p in prices]), index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "archives.csv")
    args = parser.parse_args()
    fetch(args.cache, args.manifest)
