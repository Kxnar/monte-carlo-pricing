"""Reproduce the prespecified Asian put comparison in results/contract-grid-v1."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import lzma
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from split_study import BLOCK, HESTON, REFERENCES, averages, draw
from mcpricing.asian import geometric_put
from mcpricing.conditioning import gbm_known_part, heston_known_part, smoothed_remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM
from mcpricing.heston import heston_geometric_put
from mcpricing.qmc import brownian_matrix, randomised_means
from mcpricing.workbench_common import stable_seed

ROOT = Path(__file__).resolve().parents[1]
SEED = 27182818
PILOT, HOLDOUT = 32, 64
BUDGETS = tuple(2**i for i in range(4, 24))
SETS, FIT_SETS, FIT_PATHS = 4, 32, 65536
METHODS = ("MC", "split", "Sobol", "Sobol split")


def cases():
    for number, (i, j, k, l) in enumerate(product(range(4), range(3), range(2), range(2)), 1):
        strike, vol = (60, 85, 100, 120)[i], (.2, .45, .8)[j]
        term, m = (.5, 2.)[k], (2, 12)[l]
        model = GBM(rate=.05 if (i+j+k+l) % 2 else -.01, volatility=vol)
        times = tuple(term*t/m for t in range(1, m+1))
        yield f"G{number:02}", .005, model, AsianPut(strike, times, term)
    for number, (strike, days, m) in enumerate(product((80, 100), (91, 365), (2, 12)), 1):
        times = tuple(round(days*t/m)/365 for t in range(1, m+1))
        yield f"T{number}", .0001, GBM(), AsianPut(strike, times, days/365)
    for case, strike in product("ABC", (80, 100)):
        model, times = HESTON[case][:2]
        yield f"{case}-{strike}", .005, model, AsianPut(strike, times, times[-1])


def reference(name, model, put):
    if isinstance(model, GBM):
        ref = asian_put_reference(model, put)
        return ref.price, ref.refinement
    data = json.loads((REFERENCES/f"case-{name[0]}.json").read_text())
    assert data["model"] == asdict(model)
    index = data["strikes"].index(put.strike)
    return data["prices"][index], data["largest_change"][index]


def sample(model, put, method, paths, seed, *, fit=False, slope=None):
    """One price or a pilot regression. Both integrands see the same increments."""
    sobol, split = method.startswith("Sobol"), method.endswith("split")
    times = put.fixing_times
    if split:
        known = (gbm_known_part(model, put) if isinstance(model, GBM)
                 else heston_known_part(model, put, backend="numpy"))
        discount = math.exp(-model.rate*put.maturity)
    elif not fit:
        known = (geometric_put(model, put) if isinstance(model, GBM)
                 else heston_geometric_put(model, put).price)

    def values(means, sds, normals):
        if split:
            return (smoothed_remainder(model.spot, put.strike, means, sds, normals, backend="numpy"),)
        a, g = averages(model.spot, means, sds, normals)
        return put.payoff(model, a), put.payoff(model, g)

    if sobol:
        dt = np.diff(times, prepend=0.)[:, None]
        # PCA produces levels. Differencing and normalising gives the increments
        # used by both the ordinary payoff and the conditional integrand.
        rotation = np.diff(brownian_matrix(times, "pca"), axis=0, prepend=0.)/np.sqrt(dt)
        drift = (model.rate-model.dividend-.5*model.volatility**2)*dt
        sd = model.volatility*np.sqrt(dt)

        def integrand(z):
            normals = rotation @ z.T
            return values(np.broadcast_to(drift, normals.shape), np.broadcast_to(sd, normals.shape), normals)

        samples = randomised_means(integrand, len(times), paths//SETS, FIT_SETS if fit else SETS, seed)
    else:
        rng = np.random.default_rng(seed)
        blocks = []
        count = FIT_PATHS if fit else paths
        for start in range(0, count, BLOCK):
            means, sds, normals = draw(model, times, min(BLOCK, count-start), rng)
            block = values(means[0], sds[0], normals)
            blocks.append(block if fit else [v.sum() for v in block])
        samples = np.concatenate(blocks, axis=1) if fit else np.sum(blocks, axis=0)/count
    if fit:
        covariance, variance = np.cov(samples)[:, 1]
        return float(covariance/variance) if variance > 0 else 0.
    if split:
        return float(known+discount*np.mean(samples[0]))
    return float(np.mean(samples[0]-slope*(samples[1]-known)))


def rmse(rows, ref):
    return math.sqrt(sum((row[0]-ref)**2 for row in rows)/len(rows))


class Clock:
    """Yield the lock between slices and whenever the machine is busy."""
    def __init__(self, lock):
        import fcntl
        self.flock = fcntl
        self.lock = lock
        self.until = 0

    def measure(self, fn, *args, **kwargs):
        while True:
            if time.monotonic() >= self.until:
                self.flock.flock(self.lock, self.flock.LOCK_UN)
                self.flock.flock(self.lock, self.flock.LOCK_EX)
                self.until = time.monotonic()+58
            load = os.getloadavg()[0]
            if load <= 2.5:
                break
            self.flock.flock(self.lock, self.flock.LOCK_UN)
            self.until = 0
            time.sleep(5)
        start = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        return [result, time.perf_counter_ns()-start, round(load, 3)]


def study(case, measure):
    name, target, model, put = case
    record = dict(name=name, target=target, model=asdict(model), put=asdict(put))
    try:
        ref, change = reference(name, model, put)
    except ArithmeticError as error:
        return dict(record, excluded=str(error))
    if not math.isfinite(ref) or not math.isfinite(change):
        return dict(record, excluded="nonfinite reference")
    record.update(reference=ref, change=change)
    if change > target/100:
        return dict(record, excluded="refinement")
    methods = METHODS if isinstance(model, GBM) else METHODS[:2]
    record["methods"] = results = {}

    def trial(method, stage, paths, i=0, **options):
        sampler = "Sobol" if method.startswith("Sobol") else "MC"
        seed = stable_seed(SEED, name, sampler, stage, i)
        return measure(sample, model, put, method, paths, seed, **options)

    selected = {}
    for method in methods:
        fits, pilots = [], []
        results[method] = dict(fits=fits, pilots=pilots, holdout=[])
        trial(method, "warm", 256, slope=1.)
        slope = None
        for paths in BUDGETS:
            if method == "Sobol" or (method == "MC" and not fits):
                fits.append(trial(method, "fit", paths, fit=True))
                slope = fits[-1][0]
            rows = [trial(method, "pilot", paths, i, slope=slope) for i in range(PILOT)]
            pilots.append(rows)
            if rmse(rows, ref) <= target:
                selected[method] = paths, slope
                break

    for i in range(HOLDOUT):
        for method in (selected if i % 2 == 0 else reversed(selected)):
            paths, slope = selected[method]
            results[method]["holdout"].append(trial(method, "holdout", paths, i, slope=slope))
    return record


def run(folder, lock_path):
    """Replay completed calls from a private journal. Distribute only the packed records."""
    if any(os.environ.get(key) != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before starting.")
    folder.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), *sorted((ROOT/"mcpricing").glob("*.py")),
               ROOT/"benchmarks/split_study.py", ROOT/"benchmarks/heston_reference.py"]
    meta = dict(seed=SEED, python=platform.python_version(), numpy=np.__version__,
                source={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sources},
                columns=["price or slope", "wall ns", "one-minute load"])
    manifest = folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("Source or environment changed. Use a fresh folder.")
    manifest.write_text(json.dumps(meta))
    records = []
    with lock_path.open("a") as lock:
        clock = Clock(lock)
        for case in cases():
            path = folder/(case[0]+".jsonl")
            with path.open("a+") as journal:
                journal.seek(0)
                previous = iter(journal.readlines())

                def measure(*args, **kwargs):
                    line = next(previous, None)
                    if line is not None:
                        return json.loads(line)
                    row = clock.measure(*args, **kwargs)
                    journal.write(json.dumps(row, allow_nan=False)+"\n")
                    journal.flush()
                    return row

                records.append(study(case, measure))
                print(case[0], "complete", flush=True)
    with lzma.open(folder/"runs.json.xz", "wt") as file:
        json.dump(dict(meta, cases=records), file, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    options = parser.parse_args()
    run(options.output, options.lock)
