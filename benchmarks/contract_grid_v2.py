"""Run the prepared Black-Scholes study defined in results/contract-grid-v2/PLAN.md."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import lzma
import math
import os
from pathlib import Path
import platform

import numpy as np

from contract_grid import (BUDGETS, FIT_PATHS, HOLDOUT, PILOT, ROOT, Clock,
                           cases as original_cases, reference, rmse, stable_seed)
from mcpricing.gbm import AsianPut, GBM
from mcpricing.prepared import METHODS, prepare

ROOT_SEED = 16180339
CONTRACT_SEED = 31415926


def cases():
    for case in original_cases():
        if isinstance(case[2], GBM):
            yield case

    rng = np.random.default_rng(CONTRACT_SEED)
    n = 24
    columns = [(rng.permutation(n)+rng.random(n))/n for _ in range(5)]
    for i, (k, s, t, r, count) in enumerate(zip(*columns), 1):
        model = GBM(rate=float(-.01+.06*r), volatility=float(.2+.6*s))
        term, m = float(.5+1.5*t), int(2+11*count)
        dates = tuple(term*j/m for j in range(1, m))+(term,)
        yield f"N{i:02}", .005, model, AsianPut(float(60+60*k), dates, term)


def rule(volatility, term):
    return "Rotated split" if volatility*math.sqrt(term) >= .8 else "split"


def study(case, measure):
    name, target, model, put = case
    record = dict(name=name, target=target, model=asdict(model), put=asdict(put),
                  rule=rule(model.volatility, put.maturity))
    try:
        ref, change = reference(name, model, put)
    except ArithmeticError as error:
        return dict(record, excluded=str(error))
    if not math.isfinite(ref) or not math.isfinite(change):
        return dict(record, excluded="nonfinite reference")
    record.update(reference=ref, change=change)
    if change > target/100:
        return dict(record, excluded="refinement")

    def trial(method, stage, paths, i=0, **kwargs):
        sampler = "MC" if method in ("MC", "split") else "Sobol"
        seed = stable_seed(ROOT_SEED, name, sampler, stage, i)
        return measure(pricers[method], paths, seed, **kwargs)

    pricers, selected = {}, {}
    record["methods"] = results = {}
    for method in METHODS:
        # A resumed process must rebuild the callable, retaining the original setup timing.
        fn, ns, load = measure(prepare, model, put, method)
        pricers[method] = fn
        fits, pilots = [], []
        results[method] = dict(setup=[ns, load], fits=fits, pilots=pilots, holdout=[])
        trial(method, "warm", 256, slope=1.)
        slope = None
        for paths in BUDGETS:
            if method == "Sobol" or (method == "MC" and not fits):
                fits.append(trial(method, "fit", FIT_PATHS if method == "MC" else paths, fit=True))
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
    if any(os.environ.get(key) != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        raise ValueError("Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before starting.")
    folder.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), ROOT/"benchmarks/contract_grid.py", *sorted((ROOT/"mcpricing").glob("*.py")),
               ROOT/"benchmarks/split_study.py", ROOT/"benchmarks/heston_reference.py"]
    meta = dict(seed=ROOT_SEED, contract_seed=CONTRACT_SEED, python=platform.python_version(), numpy=np.__version__,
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

                def measure(fn, *args, **kwargs):
                    line = next(previous, None)
                    if line is not None:
                        row = json.loads(line)
                        if fn is prepare:
                            row[0] = prepare(*args)
                        return row
                    row = clock.measure(fn, *args, **kwargs)
                    saved = [None, *row[1:]] if fn is prepare else row
                    journal.write(json.dumps(saved, allow_nan=False)+"\n")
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
