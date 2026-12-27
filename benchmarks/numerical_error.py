"""Run the paired study in results/numerical-error-v1/PLAN.md."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from itertools import product
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np

from conditional_reference import check_reference, direct, exact
from split_study import HESTON, draw
from mcpricing import conditioning
from mcpricing.conditional_cdf import cdf_remainder
from mcpricing.gbm import AsianPut, GBM

SEED = 408031
SIZES = (256, 1024, 4096)


def cases():
    def gbm(vol, rate, years, strike, m):
        dates = tuple(years*j/m for j in range(1, m))+(years,)
        return GBM(rate=rate, volatility=vol), AsianPut(strike, dates, years)

    rng = np.random.default_rng(SEED)

    def log_uniform(a, b):
        return math.exp(rng.uniform(math.log(a), math.log(b)))

    for _ in range(32):
        yield gbm(log_uniform(1e-5, 2), rng.uniform(-.15, .15), log_uniform(1/3650, 8),
                  log_uniform(25, 400), int(rng.choice([2, 4, 12, 52, 252])))
    for vol in (1e-5, .0001, .0002, .0005, .001, .0011, .0015, .005):
        yield gbm(vol, .05, 8., 100*math.exp(.303), 2)
    for m, term, vol, k in product((2, 252), (1/3650, 8.), (1e-5, 2.), (25., 100., 400.)):
        yield gbm(vol, 0., term, k, m)
    for vol in (.05, .1, .2, .4, .6, .8):
        yield gbm(vol, 0., 1., 100., 12)
    c, times = HESTON["C"][:2]
    for k in (80., 100., 120.):
        yield c, AsianPut(k, times, 1.)
    for rho in (-.99999, .99999):
        yield replace(c, rho=rho), AsianPut(100., times, 1.)


def screen(model, put):
    if not isinstance(model, GBM):
        return "n/a"
    try:
        conditioning._check_gbm_band(model, put.fixing_times, [put.strike])
    except ValueError as exc:
        if "too wide" not in str(exc):
            raise
        return "reject"
    return "allow"


def six(args, counts):
    """Count actual scalar exponentials, including the sampled payoff fallback."""
    original = conditioning._band

    class Counted:
        phase = "exp"

        def __getattr__(self, name):
            return getattr(np, name)

        def exp(self, x):
            counts[self.phase] += x.size
            return np.exp(x)

        def band(self, *args):
            self.phase = "root_exp"
            result = original(*args)
            self.phase = "exp"
            counts["fallback"] = 0 if result[-1] is None else len(result[-1][0])
            return result

    proxy = Counted()
    with patch.object(conditioning, "np", proxy), patch.object(conditioning, "_band", proxy.band):
        return conditioning.smoothed_remainder(*args, backend="numpy")


def metrics(reference, values):
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite conditional price")
    delta = values-reference
    error = abs(delta)
    se = reference.std(ddof=1)/math.sqrt(len(delta))
    mean = delta.mean()
    worst = error.max()
    return dict(se=se, mean=mean, mae=error.mean(), median=np.median(error), worst=worst,
                index=error.argmax(), mean_se=abs(mean)/se if se else None,
                worst_se=worst/se if se else None, negative=(values < 0).sum(),
                flag=bool(abs(mean) > max(1e-10, .01*se) or worst > 1e-6))


def study(i, model, put, save=None):
    rng = np.random.default_rng([SEED, i])
    mu, sd, z = draw(model, put.fixing_times, SIZES[-1], rng)
    args = model.spot, put.strike, mu[0], sd[0], z
    discount = math.exp(-model.rate*put.maturity)
    ref = discount*direct(*args)
    details = dict(case=i, vol=getattr(model, "volatility", None), rho=getattr(model, "rho", None),
                   carry=model.rate-model.dividend, years=put.maturity, strike=put.strike,
                   dates=len(put.fixing_times), screen=screen(model, put))
    paths = {"reference": ref}
    indices = set(range(16))
    rows = []
    for method in ("six", "cdf"):
        counts = Counter()
        result = six(args, counts) if method == "six" else cdf_remainder(*args, counts=counts)
        paths[method] = discount*result
        for n in SIZES:
            stats = metrics(ref[:n], paths[method][:n])
            indices.add(stats["index"])
            rows.append(dict(**details, method=method, paths=n, **stats,
                             **{key: counts[key] if n == SIZES[-1] else None
                                for key in ("exp", "erfc", "root_exp", "fallback")}))
    changes = []
    for j in sorted(indices):
        oracle = discount*exact(*args[:2], *(a[:, j] for a in args[2:]))
        check_reference(oracle, ref[j])
        changes.append(abs(oracle-ref[j]))
    if save is not None:
        np.savez(save/f"paths-{i}.npz", **paths)
    for row in rows:
        yield dict(row, checks=len(indices), discrepancy=max(changes))


def decision(rows):
    """Apply the replacement gate after all reference comparisons pass."""
    full = [r for r in rows if r["paths"] == SIZES[-1]]
    six = [r for r in full if r["method"] == "six"]
    cdf = [r for r in full if r["method"] == "cdf"]
    costs = lambda group: sum(r["exp"]+r["erfc"] for r in group)
    worst = lambda group: max(abs(r["mean"]) for r in group)
    return (not any(r["flag"] or r["negative"] for r in rows if r["method"] == "cdf")
            and worst(cdf) < worst(six) and costs(cdf) <= costs(six))


def run(folder, save_paths=False):
    folder.mkdir(parents=True, exist_ok=True)
    panel = []
    with (folder/"panel.csv").open("x", newline="") as f:
        for i, case in enumerate(cases(), 1):
            rows = list(study(i, *case, save=folder if save_paths else None))
            panel.extend(rows)
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(i, rows[2]["mean"], rows[-1]["mean"], flush=True)
    flagged = {r["case"] for r in panel if r["method"] == "six" and r["flag"]}
    full = [r for r in panel if r["method"] == "six" and r["paths"] == SIZES[-1]]
    print("Screen and error flag", Counter((r["screen"], r["case"] in flagged) for r in full))
    print("Five worst", [r["case"] for r in sorted(full, key=lambda r: -abs(r["mean"]))[:5]])
    print("Adopt CDF" if decision(panel) else "Keep six nodes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--save-paths", action="store_true")
    options = parser.parse_args()
    run(options.output, options.save_paths)
