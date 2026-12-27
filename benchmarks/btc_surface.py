"""Rebuild the two BTC volatility surfaces. Run from the checkout as a module."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, roots_legendre

from mcpricing.heston import Heston, log_geometric_transform

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/btc-surface-v1"
DATES = ("2023-08-15", "2023-08-18")
STARTS = ((.09, 1, .25, .5, -.5), (.25, 4, .16, 1, 0), (.49, 10, .36, 2, .5))
BOUNDS = ((.005, .1, .005, .05, -.95), (2, 20, 2, 4, .95))


def archive(folder, date, spot=False):
    name = f"BTCUSDT-{'1h' if spot else 'EOHSummary'}-{date}.zip"
    sub = "spot/daily/klines/BTCUSDT/1h" if spot else "option/daily/EOHSummary/BTCUSDT"
    path = folder / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"https://data.binance.vision/data/{sub}/{name}", timeout=30) as response:
            data = response.read()
    hashes = {name: h for h, name in (line.split() for line in
              (STUDY / "archives.sha256").read_text().splitlines())}
    if sha256(data).hexdigest() != hashes[name]:
        raise ValueError(f"Archive changed: {name}")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with ZipFile(io.BytesIO(data)) as z:
        return io.StringIO(z.read(name[:-4]+".csv").decode())


def black(x, t, vol):
    """Undiscounted OTM premium divided by forward, x = log(K/F)."""
    s = vol*np.sqrt(t)
    sign = np.where(x < 0, -1., 1.)
    d = -x/s + .5*s
    return sign*(ndtr(sign*d) - np.exp(x)*ndtr(sign*(d-s)))


def implied(x, t, premium):
    # Bisection with saturation for solver trial points outside the IV range.
    low, high = 0., 5.
    for _ in range(46):
        mid = (low+high)*.5
        below = black(x, t, mid) < premium
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    return (low+high)*.5


def quote(row):
    fields = ("best_bid_price", "best_ask_price", "best_bid_qty", "best_ask_qty")
    bid, ask, bq, aq = vals = [float(row[k] or 'nan') for k in fields]
    if all(map(math.isfinite, vals)) and 0 < bid < ask and min(bq, aq) > 0:
        return bid, ask


def chain(rows, date):
    books = defaultdict(dict)
    counted = Counter()
    for row in rows:
        if row["date"] != date or int(row["hour"]) != 12:
            continue
        _, expiry, k, side = row["symbol"].split("-")
        key = (float(k), side)
        if key in books[expiry]:
            raise ValueError("duplicate contract")
        books[expiry][key] = quote(row)
        counted["contracts"] += 1
        counted["bad_book"] += books[expiry][key] is None
    points = []
    for expiry, book in sorted(books.items()):
        end = datetime.strptime(expiry+"08", "%y%m%d%H")
        days = (end-datetime.fromisoformat(date+"T12:00")).total_seconds()/86400
        strikes = sorted({k for k, side in book})
        counted["listed_strikes"] += len(strikes)
        if not 5 <= days <= 365:
            counted["tenor"] += len(strikes)
            continue
        test = set(strikes[2::4])
        forwards = []
        for k in strikes:
            c, p = book.get((k, "C")), book.get((k, "P"))
            if k not in test and c and p:
                forwards.append(k + (sum(c)-sum(p))/2)
        if len(forwards) < 3:
            counted["no_forward"] += len(strikes)
            continue
        f = float(np.median(forwards))
        bucket = []
        for k in strikes:
            pair = book.get((k, "C" if k >= f else "P"))
            x, t = math.log(k/f), days/365
            if not pair:
                counted["no_otm"] += 1
                continue
            bid, ask = np.array(pair)/f
            if abs(x) > .35:
                counted["wing"] += 1
            elif ask-bid > .3*(bid+ask):
                counted["wide"] += 1
            elif not black(x, t, .01) < bid < ask < black(x, t, 3.):
                counted["bounds"] += 1
            else:
                bucket.append((x, t, k in test, bid, (bid+ask)/2, ask))
        if sum(not r[2] for r in bucket) >= 4:
            points.extend(bucket)
        else:
            counted["thin"] += len(bucket)
    x, t, test, *prices = np.array(points).T
    return x, t, test.astype(bool), implied(x, t, prices), dict(counted)


class Premium:
    """Lewis inversion, batched by expiry. One transform per node and expiry."""
    def __init__(self, x, t):
        self.x, self.t = x, t
        self.parts = []
        # Gauss-Legendre on geometrically widening intervals resolves the pole
        # near zero and the oscillatory tail without a strike-dependent mesh.
        u, w = roots_legendre(48)
        bounds = [0, 1, 4, 16, 64, 128, 256, 512, 768, 1024]
        a, b = np.array(bounds[:-1])[:, None], np.array(bounds[1:])[:, None]
        y = ((a+b+(b-a)*u)/2).ravel()
        self.z = .5+1j*y
        weights = ((b-a)*w/2).ravel()/(math.pi*(.25+y*y))
        for term in np.unique(t):
            i = np.flatnonzero(t == term)
            kernel = np.exp(x[i, None]*(1-self.z))*weights
            self.parts.append((term, i, kernel))

    def __call__(self, params):
        model = Heston(1, 0, 0, *params)
        out = np.exp(np.minimum(self.x, 0.))
        for term, i, kernel in self.parts:
            out[i] -= (kernel @ log_geometric_transform(model, [term], self.z)).real
        return out

    def vols(self, params):
        return implied(self.x, self.t, self(params))


def calibrate(x, t, band):
    lo, target, hi = band
    width = np.maximum(.01, (hi-lo)/2)
    engine = Premium(x, t)
    def residual(p):
        return (engine.vols(p)-target)/width

    fits = []
    for start in STARTS:
        result = least_squares(residual, start, bounds=BOUNDS, x_scale="jac",
                               diff_step=1e-4, max_nfev=180)
        fits.append(dict(params=result.x.tolist(), loss=2*result.cost, status=result.status))
    return fits, np.array(min(fits, key=lambda f: f['loss'])['params'])


def baselines(x, t, band, train):
    lo, target, hi = band
    w = 1/np.maximum(.01, (hi-lo)/2)[train]
    flat = np.average(target[train], weights=w*w)
    z = x/np.sqrt(t)
    mat = np.column_stack((t[:, None] == np.unique(t), z, z*z))
    beta = np.linalg.lstsq(mat[train]*w[:, None], target[train]*w, rcond=None)[0]
    return np.full_like(x, flat), mat@beta


def score(band, fitted):
    lo, target, hi = band
    diff = fitted-target
    return dict(n=len(diff), rmse_pp=100*np.sqrt(np.mean(diff**2)),
                inside=int(np.sum((lo <= fitted) & (fitted <= hi))))


def quantlib(x, t, params):
    """Map fractional tenors to one QuantLib year by scaling the variance clock."""
    import QuantLib as ql
    settings = ql.Settings.instance()
    old = settings.evaluationDate
    day = ql.Date(1, 1, 2023)
    try:
        settings.evaluationDate = day
        zero = ql.YieldTermStructureHandle(ql.FlatForward(day, 0., ql.Actual365Fixed()))
        spot = ql.QuoteHandle(ql.SimpleQuote(1.))
        out = np.empty_like(x)
        for term in np.unique(t):
            v, k, theta, xi, rho = params
            process = ql.HestonProcess(zero, zero, spot, term*v, term*k, term*theta, term*xi, rho)
            engine = ql.AnalyticHestonEngine(ql.HestonModel(process), 1e-11, 100000)
            for i in np.flatnonzero(t == term):
                side = ql.Option.Put if x[i] < 0 else ql.Option.Call
                payoff = ql.PlainVanillaPayoff(side, math.exp(x[i]))
                opt = ql.VanillaOption(payoff, ql.EuropeanExercise(day+365))
                opt.setPricingEngine(engine)
                out[i] = opt.NPV()
        return out
    finally:
        settings.evaluationDate = old


def surface(params, terms):
    # Test the same forward-normalised coordinates that the visitor sees.
    xs = np.linspace(-.35, .35, 71)
    x, t = np.tile(xs, len(terms)), np.repeat(terms, len(xs))
    prices = Premium(x, t)(params)
    calls = (prices+np.maximum(1-np.exp(x), 0)).reshape(len(terms), -1)
    slopes = np.diff(calls)/np.diff(np.exp(xs))
    margins = dict(lower=prices, upper=1-calls, decreasing=-slopes, vertical=slopes+1,
                   convex=np.diff(slopes), calendar=np.diff(calls, axis=0))
    checks = {k: dict(minimum=float(np.min(v)), violations=int((v < -1e-8).sum()))
              for k, v in margins.items()}
    vol = implied(x, t, prices)
    if np.any((vol < .00001) | (vol > 4.99999)):
        raise ArithmeticError("Surface inversion out of range")
    return checks, (100*vol.reshape(len(terms), -1)).round(3).tolist()


def recovery():
    truth = np.array([.16, 2., .25, .8, -.45])
    t = np.repeat(np.array([14, 30, 60, 120, 200, 320])/365, 13)
    x = np.tile(np.linspace(-1.4, 1.4, 13), 6)*.4*np.sqrt(t)
    exact = implied(x, t, quantlib(x, t, truth))
    trials = []
    for seed in (0, 71, 72, 73):
        jitter = np.random.default_rng(seed).uniform(-.006, .006, len(x)) if seed else 0
        mid = exact+jitter
        fits, p = calibrate(x, t, np.array([mid-.006, mid, mid+.006]))
        trials.append(dict(seed=seed, estimate=p.tolist(),
                           max_relative_error=max(abs(p/truth-1)),
                           rmse_pp=100*np.mean((Premium(x, t).vols(p)-exact)**2)**.5))
    return dict(truth=truth.tolist(), trials=trials)


def asian(params, flat):
    from mcpricing.convolution import asian_put_reference
    from mcpricing.gbm import GBM, AsianPut
    from mcpricing.split_greeks import price_with_greeks
    put = AsianPut(100, (7/365, 14/365, 21/365, 28/365), 28/365)
    base = asian_put_reference(GBM(100, 0, 0, flat), put).price
    model = Heston(100, 0, 0, *params)
    estimates = []
    for steps in (4, 16, 64):
        run = price_with_greeks(model, put, n_paths=65536, steps=steps,
                                seed=2026+steps, backend="numpy", diagnostics=True)
        estimates.append(dict(steps=steps, price=run.price, se=run.standard_errors[0],
                              integral_check=run.numerical_error))
    return dict(flat=base, heston=estimates)


def study(folder, date):
    bars = list(csv.reader(archive(folder, date, spot=True)))[:12]
    span = max(float(b[2]) for b in bars)/min(float(b[3]) for b in bars)-1
    x, t, held, band, counts = chain(csv.DictReader(archive(folder, date)), date)
    fits, params = calibrate(x[~held], t[~held], band[:, ~held])
    flat, smile = baselines(x, t, band, ~held)
    price = Premium(x, t)(params)
    heston = implied(x, t, price)
    gap = abs(price-quantlib(x, t, params))
    if max(gap) > 1e-7 or max(abs(black(x, t, heston)-price)) > 1e-10:
        raise ArithmeticError(f"Check inversion or quadrature: {max(gap)}")
    models = dict(flat=flat, quadratic=smile, heston=heston)
    validation = {name: score(band[:, held], v[held]) for name, v in models.items()}
    terms = np.unique(t)
    grid = np.unique(np.r_[terms, np.linspace(np.sqrt(terms[0]), np.sqrt(terms[-1]), 25)[1:-1]**2])
    checks, mesh = surface(params, grid)
    slices = [dict(days=round(term*365, 3), expiry=bool(term in terms), line=line)
              for term, line in zip(grid, mesh)]
    # Publish only broad, disjoint groups. Never write individual market IVs,
    # residuals, original strikes, forwards, or bid/ask bounds.
    groups = []
    for long in (False, True):
        for bucket in range(3):
            mask = ((t > 60/365) == long) & (np.digitize(x, [-.08, .08]) == bucket)
            if mask.sum() < 5:
                raise ValueError("Cannot publish a small group")
            groups.append(dict(n=int(mask.sum()),
                               mae_pp=round(100*np.mean(abs(heston[mask]-band[1, mask])), 2)))
    result = dict(date=date, groups=groups, range_pct=100*span, filters=counts, fits=fits,
                  selected=params.tolist(), flat_iv=flat[0], validation=validation,
                  max_quantlib_gap=max(gap), arbitrage=checks, asian=asian(params, flat[0]))
    return result, slices


def write(folder, output):
    report, charts = [], []
    for date in DATES:
        result, slices = study(folder, date)
        report.append(result)
        charts.append(dict(date=date, groups=result["groups"], slices=slices, validation=result["validation"],
                           asian=result["asian"], flat_iv=result["flat_iv"]))
    data = dict(recovery=recovery(), days=report)
    output.mkdir(parents=True, exist_ok=True)
    (output/"checks.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    body = json.dumps(charts, allow_nan=False, separators=(",", ":"))
    (output/"surface.js").write_text(
        "// Derived from Binance Vision · CC BY-NC-SA 4.0 · see FINDINGS.md\n"
        + "const markets = "+body+";\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.cache, args.output)
