"""Reproduce the locked BTC study. Keep all archives outside the checkout."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from benchmarks import btc_surface as v1
from benchmarks.btc_models import Bates, asian, fit, fit_bates, quantlib_bates
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM

STUDY = v1.ROOT/"results/btc-surface-v2"
DATES = tuple("2023-"+d for d in ("06-10", "06-11", "06-21", "06-22", "07-15",
                                   "07-16", "09-02", "09-03", "10-16", "10-17"))


def archive(folder, date, spot, hashes):
    name = f"BTCUSDT-{'1h' if spot else 'EOHSummary'}-{date}.zip"
    sub = "spot/daily/klines/BTCUSDT/1h" if spot else "option/daily/EOHSummary/BTCUSDT"
    path = folder/name
    if not path.exists():
        with urlopen(f"https://data.binance.vision/data/{sub}/{name}", timeout=30) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    digest = sha256(data).hexdigest()
    if hashes.setdefault(name, digest) != digest:
        raise ValueError(f"Archive changed: {name}")
    with ZipFile(io.BytesIO(data)) as z:
        rows = z.read(name[:-4]+".csv").decode()
    if not path.exists():
        path.write_bytes(data)
    return io.StringIO(rows)


def recovery():
    truth = np.array([.16, 2., .25, .8, -.45, 2.4, -.08, .13])
    t = np.repeat(np.array([10, 20, 45, 90, 180, 320])/365, 15)
    x = np.tile(np.linspace(-2, 2, 15), 6)*.4*np.sqrt(t)
    price = quantlib_bates(x, t, truth)
    exact = v1.implied(x, t, price)
    trials = []
    for seed in (0, 71, 72, 73):
        noise = np.random.default_rng(seed).uniform(-.006, .006, len(x)) if seed else 0
        mid = exact+noise
        _, p = fit_bates(x, t, [mid-.006, mid, mid+.006])
        trials.append(dict(seed=seed, estimate=p.tolist(), max_relative_error=max(abs(p/truth-1))))
    zero = truth.copy()
    zero[5] = 0
    return dict(truth=truth.tolist(), trials=trials,
                quantlib_gap=max(abs(price-Bates(x, t)(truth))),
                zero_jump_gap=max(abs(Bates(x, t)(zero)-v1.Premium(x, t)(zero[:5]))))


def scores(prediction, band):
    if band.shape[1] < 5:
        return None
    return {name: v1.score(band, vols) for name, vols in prediction.items()}


def grid(predict, terms):
    # Only smooth models, on the same regular log-strike grid for every date.
    # Never export the interpolator, which passes through observed vols.
    days = np.linspace(np.sqrt(terms[0]), np.sqrt(terms[-1]), 25)**2
    xs = np.linspace(-.35, .35, 71)
    x, t = np.tile(xs, len(days)), np.repeat(days, len(xs))
    predictions = predict(x, t)
    checks, mesh = {}, {}
    for name in ("svi", "heston", "bates", "quadratic", "flat"):
        vols = predictions[name]
        otm = v1.black(x, t, vols)
        calls = (otm+np.maximum(1-np.exp(x), 0)).reshape(len(days), -1)
        slopes = np.diff(calls)/np.diff(np.exp(xs))
        margins = dict(bounds=np.minimum(otm, 1-calls.ravel()), decreasing=-slopes,
                       vertical=slopes+1, convex=np.diff(slopes), calendar=np.diff(calls, axis=0))
        checks[name] = {k: int((v < -1e-8).sum()) for k, v in margins.items()}
        checks[name]["invalid_iv"] = int(((vols < 1e-5) | (vols > 4.99999)).sum())
        if name in ("svi", "heston", "bates"):
            mesh[name] = (100*vols.reshape(len(days), -1)[:, 15:56]).round(2).tolist()
    return checks, dict(days=(365*days).round(3).tolist(), mesh=mesh)


def study(folder, date, hashes, previous, downside):
    bars = list(csv.reader(archive(folder, date, True, hashes)))[:12]
    span = max(float(b[2]) for b in bars)/min(float(b[3]) for b in bars)-1
    rows = csv.DictReader(archive(folder, date, False, hashes))
    x, t, held, band, counts = v1.chain(rows, date)
    train = ~held
    test = x[held], t[held]
    carry = scores(previous(*test), band[:, held]) if previous else None
    predict, fits, h, b = fit(x[train], t[train], band[:, train])
    selected = predict(*test)
    validation = scores(selected, band[:, held])
    short = (test[0] < 0) & (test[1] < 60/365)
    for name, vols in selected.items():
        downside.setdefault(name, []).extend(abs(vols[short]-band[1, held][short]))
    checks, chart = grid(predict, np.unique(t[train]))
    gaps = dict(heston=max(abs(v1.Premium(x, t)(h)-v1.quantlib(x, t, h))),
                bates=max(abs(Bates(x, t)(b)-quantlib_bates(x, t, b))))
    put = AsianPut(100, (7/365, 14/365, 21/365, 28/365), 28/365)
    flat = selected["flat"][0]
    prices = dict(flat=asian_put_reference(GBM(100, 0, 0, flat), put).price,
                  heston=asian(np.r_[h, 0., 0., .1]), bates=asian(b))
    result = dict(date=date, range_pct=100*span, filters=counts, train=int(train.sum()),
                  held=int(held.sum()), fits=fits, validation=validation, previous=carry,
                  quantlib_gap=gaps, grid=checks, asian=prices)
    chart.update(date=date, range_pct=round(100*span, 2), train=result["train"],
                 validation=validation, previous=carry, asian=prices)
    return result, chart, predict


def write(folder, output):
    if folder.resolve().is_relative_to(v1.ROOT):
        raise ValueError("Keep the raw archive cache outside the repository")
    folder.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    manifest = STUDY/"archives.sha256"
    hashes = {n: h for h, n in (line.split() for line in manifest.read_text().splitlines())} \
        if manifest.exists() else {}
    for date in DATES:
        for spot in (True, False):
            archive(folder, date, spot, hashes)
    (output/"archives.sha256").write_text("".join(f"{h}  {n}\n" for n, h in sorted(hashes.items())))
    results, charts, downside = [], [], {}
    previous = None
    for i, date in enumerate(DATES):
        print(date, flush=True)
        report, chart, previous = study(folder, date, hashes, previous if i % 2 else None, downside)
        results.append(report)
        charts.append(chart)
    pooled = {key: dict(n=len(errors), mae_pp=100*np.mean(errors))
              for key, errors in downside.items() if len(errors) >= 5}
    data = dict(recovery=recovery(), short_downside=pooled, days=results)
    (output/"checks.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    body = json.dumps(charts, separators=(",", ":"), allow_nan=False)
    (output/"models.js").write_text(
        "// Derived from Binance Vision · CC BY-NC-SA 4.0 · see results/btc-surface-v2\n"
        + "const markets = "+body+";\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.cache, args.output)
