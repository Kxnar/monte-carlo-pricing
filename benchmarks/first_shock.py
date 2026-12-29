"""Run or summarize the prespecified discrete barrier experiments."""

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import platform

import numpy as np

from benchmarks.barrier_backward import backward_check
from mcpricing.barrier import DownAndOutPut, barrier_put_reference
from mcpricing.barrier_gamma import estimate_barrier_gamma, paired_observations
from mcpricing.gbm import GBM

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("docs/FIRST_SHOCK.md", "docs/BARRIER_CYCLES.md", "mcpricing/barrier.py",
           "mcpricing/barrier_gamma.py", "mcpricing/gbm.py", "mcpricing/quadrature.py",
           "benchmarks/barrier_backward.py", "benchmarks/first_shock.py")
GRID = tuple(itertools.product((75, 90, 98), (.10, .25, .50), (4, 12, 52, 252)))
N, REPEATS = 4096, 32
OUTPUTS = ("price", "delta", "gamma")
METHODS = ("score", "conditional", "cycles")
CHECKS = ((64, .04), (128, .02))


def contract(i):
    barrier, vol, m = GRID[i]
    return GBM(100., .03, .01, vol), DownAndOutPut(110., barrier, tuple(j/m for j in range(1, m+1)), 1.)


def reference(i):
    model, put = contract(i)
    ref = barrier_put_reference(model, put)
    coarse, fine = [backward_check(model, put, *settings) for settings in CHECKS]
    row = dict(case=i, barrier=put.barrier, volatility=model.volatility, dates=len(put.monitoring_times),
               refinement=ref.refinement, points=ref.grid_points)
    for name, c, f in zip(OUTPUTS, coarse, fine):
        row[name] = getattr(ref, name)
        row[f"{name}_backward"] = f
        row[f"{name}_backward_change"] = f - c
    return row


def repetition(i, j):
    model, put = contract(i)
    seed = 730000 + 64*i + j
    cycle_seed = 830000 + 64*i + j
    rng = np.random.Generator(np.random.PCG64(seed))
    z = rng.standard_normal((N, len(put.monitoring_times)))
    pair = paired_observations(model, put, z)
    # One independent cycle sample per path. Its stream is separate from
    # the paired observations, even if its repetition label is the same.
    cycles = estimate_barrier_gamma(model, put, n_paths=N, method="cycles", block_size=N,
                                    seed=np.random.Generator(np.random.PCG64(cycle_seed)))
    row = dict(case=i, rep=j, seed=seed, cycle_seed=cycle_seed, cycle_count=cycles.normal_draws,
               paid=np.count_nonzero(pair[0][0]), negative_prices=np.count_nonzero(pair[1][0] < 0))
    for method, observations in zip(METHODS[:2], pair):
        for name, x in zip(OUTPUTS, observations):
            row[f"{method}_{name}"] = x.mean()
            row[f"{method}_{name}_var"] = x.var(ddof=1)
    for name in OUTPUTS:
        row[f"cycles_{name}"] = getattr(cycles, name)
        row[f"cycles_{name}_var"] = getattr(cycles, name + "_se")**2 * N
    if not all(math.isfinite(value) for value in row.values()):
        raise ArithmeticError(f"Nonfinite observation at case {i}, repetition {j}")
    return row


def summarize(cases, runs):
    """One row per contract and quantity. Keep zero-SE estimates in every statistic."""
    rows = []
    for case in cases:
        sample = [run for run in runs if run["case"] == case["case"]]
        if [r["rep"] for r in sample] != list(range(REPEATS)):
            raise ValueError(f"Incomplete repetitions for case {case['case']}")
        for name in OUTPUTS:
            target = case[name]
            row = dict(case=case["case"], quantity=name, reference=target)
            for method in METHODS:
                key = f"{method}_{name}"
                x = np.array([r[key] for r in sample])
                var = np.array([r[key + "_var"] for r in sample])
                error = x - target
                row[method + "_variance"] = var.mean()
                row[method + "_mae"] = np.abs(error).mean()
                row[method + "_rmse"] = np.sqrt(np.mean(error**2))
                row[method + "_covered"] = np.count_nonzero(np.abs(error) <= 1.96*np.sqrt(var/N))
                row[method + "_zero_var"] = np.count_nonzero(var == 0)
                row[method + "_wrong_sign"] = np.count_nonzero(x * target < 0)
                row[method + "_zero"] = np.count_nonzero(x == 0)
            denom = row["conditional_variance"]
            row["variance_ratio"] = row["score_variance"] / denom if denom else None
            rows.append(row)
    return rows


def csv_data(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def read_data(folder):
    def records(stream):
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    with (folder / "cases.csv").open(encoding="utf-8") as stream:
        cases = records(stream)
    with gzip.open(folder / "runs.csv.gz", "rt", encoding="utf-8") as stream:
        runs = records(stream)
    return cases, runs


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    cases, runs = [], []
    for i in range(len(GRID)):
        print(f"Case {i}: {GRID[i]}", flush=True)
        cases.append(reference(i))
        runs.extend(repetition(i, j) for j in range(REPEATS))
    files = {"cases.csv": csv_data(cases), "runs.csv.gz": gzip.compress(csv_data(runs), mtime=0),
             "summary.csv": csv_data(summarize(cases, runs))}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    metadata = dict(
        python=platform.python_version(), numpy=np.__version__, spot=100., rate=.03, dividend=.01,
        maturity=1., strike=110., dates="j / dates for j = 1,...,dates", paths=N, repeats=REPEATS,
        generator="PCG64", paired_seed="730000 + 64*case + rep", cycle_seed="830000 + 64*case + rep",
        cycle_block_size=N, backward_points_per_sd_and_bump=CHECKS, bootstrap_seed=930000,
        sha256={source: hashlib.sha256((ROOT / source).read_bytes()).hexdigest() for source in SOURCES},
        data_sha256={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def bootstrap(runs):
    """Resample paired repetitions within each fixed case, then take the median."""
    rng = np.random.Generator(np.random.PCG64(930000))
    ratios = []
    for i in range(len(GRID)):
        sample = [r for r in runs if r["case"] == i]
        indices = rng.integers(REPEATS, size=(10000, REPEATS))
        score, conditional = [np.array([r[m + "_gamma_var"] for r in sample])[indices].mean(axis=1)
                              for m in METHODS[:2]]
        if np.any(conditional == 0):
            return None
        ratios.append(score / conditional)
    return np.quantile(np.median(ratios, axis=0), [.025, .975])


def report(folder):
    cases, runs = read_data(folder)
    stats = summarize(cases, runs)
    print("Maximum forward refinement change", max(c["refinement"] for c in cases))
    print("Negative conditional prices", sum(r["negative_prices"] for r in runs))
    for name in OUTPUTS:
        sample = [r for r in stats if r["quantity"] == name]
        ratios = [r["variance_ratio"] for r in sample if r["variance_ratio"] is not None]
        print(name, "max |backward - forward|", max(abs(c[name + "_backward"] - c[name]) for c in cases))
        print("Variance ratio (min, median, max)", np.quantile(ratios, [0, .5, 1]) if ratios else None,
              "undefined", len(sample)-len(ratios))
        for method in METHODS:
            totals = [sum(r[method+"_"+suffix] for r in sample)
                      for suffix in ("covered", "zero_var", "wrong_sign", "zero")]
            print(method, "covered, zero variance, wrong sign, zeros", totals)
        print("Cases with lower conditional RMSE", sum(r["conditional_rmse"] < r["score_rmse"]
                                                      for r in sample))
    print("Paired bootstrap percentiles for median gamma ratio", bootstrap(runs))
    for m in sorted({int(c["dates"]) for c in cases}):
        group = {c["case"] for c in cases if c["dates"] == m}
        sample = [r["cycle_count"] for r in runs if r["case"] in group]
        print(m, "dates, measured/expected cycles", np.mean(sample)/N, sum(1/j for j in range(1, m)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="run into a new results folder")
    action.add_argument("--read", type=Path, help="summarize existing records")
    args = parser.parse_args()
    if args.output:
        run(args.output)
    report(args.output or args.read)
