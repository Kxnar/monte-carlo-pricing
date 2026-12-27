"""Sensitivity checks on the two development dates only."""
from collections import defaultdict
import csv
from datetime import datetime
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from benchmarks import btc_surface as v1


def diagnose(folder, date):
    if folder.resolve().is_relative_to(v1.ROOT):
        raise ValueError("Keep the raw archive cache outside the repository")
    rows = list(csv.DictReader(v1.archive(folder, date)))
    x, t, held, band, _ = v1.chain(rows, date)
    books = defaultdict(dict)
    for row in rows:
        if int(row["hour"]) == 12 and row["date"] == date:
            _, expiry, k, side = row["symbol"].split("-")
            end = datetime.strptime(expiry+"08", "%y%m%d%H")
            days = (end-datetime.fromisoformat(date+"T12:00")).total_seconds()/86400
            books[days/365][float(k), side] = v1.quote(row)

    shifts = np.zeros_like(x)
    conflicts = pairs = 0
    for term in np.unique(t):
        book = books[term]
        intervals = []
        for j, k in enumerate(sorted({k for k, side in book})):
            c, p = book.get((k, "C")), book.get((k, "P"))
            if j % 4 != 2 and c and p:
                intervals.append((k+c[0]-p[1], k+c[1]-p[0]))
        lo, hi = np.array(intervals).T
        mids = (lo+hi)/2
        f = np.median(mids)
        conflicts += np.count_nonzero((lo > f) | (hi < f))
        pairs += len(lo)
        shifts[t == term] = np.log(np.median(mids[np.argsort(hi-lo)[:3]])/f)
    print(date, "parity conflicts", conflicts, "/", pairs,
          "largest forward move (bp)", 1e4*np.max(abs(np.expm1(shifts))))

    # Keep original contracts and premiums, using parity if the OTM side flips.
    xx = x-shifts
    calls = v1.black(x, t, band) + np.maximum(1-np.exp(x), 0)
    premiums = calls*np.exp(-shifts)-np.maximum(1-np.exp(xx), 0)
    if np.any(premiums <= 0):
        raise ValueError("Alternative forward violates intrinsic bound")
    alt = v1.implied(xx, t, premiums)
    # Separate the parameter cap from the model family on August data only.
    lo, hi = v1.BOUNDS
    with patch.object(v1, "BOUNDS", (lo, (*hi[:3], 12., hi[4]))):
        _, wide = v1.calibrate(x[~held], t[~held], band[:, ~held])
    prices = v1.Premium(x, t)(wide)
    print("xi cap 12", wide, "QuantLib gap", max(abs(prices-v1.quantlib(x, t, wide))),
          v1.score(band[:, held], v1.implied(x, t, prices)[held]))
    tight = band[2]-band[0] <= .02
    for name, z, data, train in [
        ("original", x, band, ~held), ("tight parity", xx, alt, ~held),
        ("tight books", x, band, tight & ~held), ("all", x, band, np.ones_like(held))]:
        _, p = v1.calibrate(z[train], t[train], data[:, train])
        fitted = v1.Premium(z, t).vols(p)
        print(name, "xi", p[3], "train", v1.score(data[:, train], fitted[train]),
              "original test positions", v1.score(data[:, held], fitted[held]),
              "tight test", v1.score(data[:, tight & held], fitted[tight & held]))


if __name__ == "__main__":
    for day in v1.DATES:
        diagnose(Path(sys.argv[1]), day)
