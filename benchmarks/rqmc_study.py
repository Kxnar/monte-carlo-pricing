"""Accuracy, coverage and cost of RQMC for the arithmetic Asian put.

Run from the repository root; finished output files are skipped, so a stopped run resumes:

    python -m benchmarks.rqmc_study accuracy [--cases ...]   # accuracy-<case>.json
    python -m benchmarks.rqmc_study coverage [--cases ...]   # coverage-<case>.json
    python -m benchmarks.rqmc_study timings                  # timings.json, under the bench lock

Quantity estimated: the discounted GBM price of each contract in workbench.asian_cases().
One observation: the mean over n paths. For RQMC that is one scrambled Sobol' point set,
for plain Monte Carlo n fresh independent paths, so every method uses the same number of paths.
Each observation stores the mean arithmetic payoff A and the mean geometric payoff G of the
same paths. The controlled estimate A - beta (G - E[G]) is unbiased for any beta fixed
beforehand, so all choices of beta are compared on identical paths. The choices come from a
pilot with its own random stream. Errors are taken against convolution.asian_put_reference.
"""
import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from mcpricing.asian import fit_control, geometric_put, price_asian
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import path_summaries
from mcpricing.qmc import (CONSTRUCTIONS, fit_rqmc_control, price_asian_rqmc, randomisation_means,
                           student_t_critical)
from mcpricing.workbench import _decode_asian, asian_cases, file_hash

ROOT_SEED = 20261225
STREAMS = {"pilot": 0, "accuracy": 1, "coverage": 2, "timings": 3}
SOURCES = ("mc",) + CONSTRUCTIONS
BLOCK = 4096

ACCURACY_N = tuple(2**k for k in range(6, 17))
ACCURACY_REPLICATES = 32

# 32,000 observations are cut into batches of R: 4,000 / 2,000 / 1,000 intervals for R = 8 / 16 / 32.
COVERAGE_N = (64, 1024)
COVERAGE_REPLICATES = 32_000
COVERAGE_BATCH_SIZES = (8, 16, 32)

# Both pilots cost 65,536 paths.
PILOT_N, PILOT_RANDOMISATIONS = 1024, 64

TIMING_N = {"monthly-K100": (64, 256, 1024, 4096, 16384), "stress-52": (64, 256, 1024, 4096, 16384)}
TIMING_N_OTHER = (1024,)
TIMING_RANDOMISATIONS = 32
TIMING_REPEATS = 5

CASES = {case["case_id"]: case for case in asian_cases()}
REPOSITORY = Path(__file__).resolve().parents[1]
HASHED = ("benchmarks/rqmc_study.py", "mcpricing/qmc.py", "mcpricing/asian.py", "mcpricing/gbm.py",
          "mcpricing/convolution.py", "mcpricing/workbench.py", "mcpricing/data/joe_kuo_260.txt")
# Hashed on import, so a file edited during a long run cannot be recorded as the one that ran.
def source_hashes(names):
    return {name: file_hash(REPOSITORY / name) for name in names}


SOURCE_SHA256 = source_hashes(HASHED)


def seed_for(stream, case_id, source, n):
    """Equal-length spawn keys: distinct cells never share a random stream."""
    key = (STREAMS[stream], list(CASES).index(case_id), SOURCES.index(source), int(n))
    return np.random.SeedSequence(ROOT_SEED, spawn_key=key)


def provenance(hashes=SOURCE_SHA256):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPOSITORY, capture_output=True, text=True)
    return {"command": [Path(sys.executable).name, "-m", f"benchmarks.{Path(sys.argv[0]).stem}", *sys.argv[1:]],
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "commit": commit.stdout.strip(),
            "source_sha256": hashes,
            "python": platform.python_version(), "numpy": np.__version__,
            "platform": platform.platform(), "processor": platform.processor(),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
            "root_seed": ROOT_SEED, "streams": STREAMS}


def payoff_means(source, model, contract, n, replicates, seed):
    """Rows (A, G): mean arithmetic and geometric payoff of each observation."""
    if source != "mc":
        return np.column_stack(randomisation_means(model, contract, n, replicates, seed, source, BLOCK))
    rng = np.random.default_rng(seed)
    out = np.zeros((replicates, 2))
    for r in range(replicates):
        for start in range(0, n, BLOCK):
            z = rng.standard_normal((min(BLOCK, n - start), len(contract.fixing_times)))
            paths = path_summaries(model, contract.fixing_times, z)
            out[r] += (contract.payoff(model, paths.arithmetic).sum(),
                       contract.payoff(model, paths.geometric).sum())
    return out / n


def fit_pilots(model, contract, case_id, pilot_n=PILOT_N, pilot_randomisations=PILOT_RANDOMISATIONS):
    """Frozen controls: the plain Monte Carlo fit and one fit across randomisations per construction."""
    fits = {"mc": fit_control(model, contract, pilot_paths=pilot_n * pilot_randomisations,
                              seed=seed_for("pilot", case_id, "mc", pilot_n))}
    for construction in CONSTRUCTIONS:
        fits[construction] = fit_rqmc_control(
            model, contract, n_points=pilot_n, n_randomisations=pilot_randomisations,
            seed=seed_for("pilot", case_id, construction, pilot_n), construction=construction)
    return fits


def coefficients(source, fits):
    """Every beta tried for a source; none means no control."""
    betas = {"none": 0.0, "mc_pilot": fits["mc"].coefficient, "unit": 1.0}
    if source != "mc":
        betas["rqmc_pilot"] = fits[source].coefficient
    return betas


def case_header(case_id):
    model, contract = _decode_asian(CASES[case_id])
    fits = fit_pilots(model, contract, case_id)
    header = {"case": CASES[case_id], "reference": asian_put_reference(model, contract).price,
              "geometric_mean": geometric_put(model, contract),
              "pilot": {"paths_each": PILOT_N * PILOT_RANDOMISATIONS, "rqmc_points": PILOT_N,
                        "coefficients": {name: fit.coefficient for name, fit in fits.items()}}}
    return model, contract, fits, header


def run_accuracy(case_id, smoke):
    model, contract, _, result = case_header(case_id)
    result["replicates"] = ACCURACY_REPLICATES
    result["cells"] = []
    for n in ACCURACY_N[:3] if smoke else ACCURACY_N:
        for source in SOURCES:
            means = payoff_means(source, model, contract, n, ACCURACY_REPLICATES,
                                 seed_for("accuracy", case_id, source, n))
            result["cells"].append({"source": source, "n": n, "arithmetic": means[:, 0].tolist(),
                                    "geometric": means[:, 1].tolist()})
        print(f"accuracy {case_id} n={n}", flush=True)
    return result


def run_coverage(case_id, smoke):
    model, contract, fits, result = case_header(case_id)
    replicates = 320 if smoke else COVERAGE_REPLICATES
    result["replicates"] = replicates
    result["cells"] = []
    for n in COVERAGE_N:
        for source in SOURCES:
            means = payoff_means(source, model, contract, n, replicates,
                                 seed_for("coverage", case_id, source, n))
            for control, beta in coefficients(source, fits).items():
                errors = (means[:, 0] - result["reference"]
                          - beta * (means[:, 1] - result["geometric_mean"]))
                result["cells"].append({
                    "source": source, "n": n, "control": control, "coefficient": beta,
                    **error_summary(errors),
                    "intervals": [interval_counts(errors, size) for size in COVERAGE_BATCH_SIZES]})
            # Second moments of (A, G), enough to recompute the best beta afterwards.
            result.setdefault("payoff_covariance", []).append(
                {"source": source, "n": n, "covariance": np.cov(means.T).tolist()})
            print(f"coverage {case_id} n={n} {source}", flush=True)
    return result


def error_summary(errors):
    """Size and shape of the error of one observation; ratios are null when the error is constant."""
    summary = {"bias": errors.mean(), "sd": errors.std(ddof=1),
               "rmse": float(np.sqrt(np.mean(errors**2))),
               "rmse_relative_se": None, "skewness": None, "excess_kurtosis": None}
    if errors.std() > 0:
        z = (errors - errors.mean()) / errors.std()
        # Delta method: se(rmse) / rmse = se(mean square) / (2 mean square).
        summary["rmse_relative_se"] = float(np.std(errors**2) / np.mean(errors**2) / np.sqrt(len(errors)) / 2)
        summary["skewness"] = float(np.mean(z**3))
        summary["excess_kurtosis"] = float(np.mean(z**4) - 3)
    return summary


def interval_counts(errors, size):
    """How often a nominal 95% Student-t interval from `size` observations misses, and on which side."""
    batches = errors.reshape(-1, size)
    centre = batches.mean(axis=1)
    half = student_t_critical(size - 1) * batches.std(axis=1, ddof=1) / np.sqrt(size)
    return {"randomisations": size, "intervals": len(batches),
            "too_low": int(np.sum(centre + half < 0)), "too_high": int(np.sum(centre - half > 0)),
            "mean_half_width": half.mean()}


@contextmanager
def bench_lock():
    """Machine-wide timing lock: an atomically created directory, always removed."""
    path = Path(tempfile.gettempdir()) / "mcpricing-bench.lock"
    while True:
        try:
            path.mkdir()
            break
        except FileExistsError:
            time.sleep(1)
    try:
        yield
    finally:
        path.rmdir()


def run_timings(smoke, lock_held):
    """Seconds per complete estimate: all of price_asian or price_asian_rqmc for 32 n paths.

    Normals (or Sobol' points, scrambling and the inverse normal), paths, payoffs and the error
    bar are included. The pilot fits are timed separately. Every repeat visits all jobs in a
    fresh random order, so slow drift of the machine is spread over the methods.
    """
    jobs = []
    for case_id, case in CASES.items():
        model, contract = _decode_asian(case)
        fits = fit_pilots(model, contract, case_id)
        jobs.append((case_id, PILOT_N, "pilot-mc", lambda m=model, c=contract: fit_control(
            m, c, pilot_paths=PILOT_N * PILOT_RANDOMISATIONS, seed=1)))
        for name in CONSTRUCTIONS:
            jobs.append((case_id, PILOT_N, f"pilot-{name}", lambda m=model, c=contract, k=name:
                         fit_rqmc_control(m, c, n_points=PILOT_N, n_randomisations=PILOT_RANDOMISATIONS,
                                          seed=1, construction=k)))
        for n in (64,) if smoke else TIMING_N.get(case_id, TIMING_N_OTHER):
            for control in (None, fits["mc"]):
                suffix = "+control" if control else ""
                seed = seed_for("timings", case_id, "mc", n)
                jobs.append((case_id, n, "mc" + suffix, lambda m=model, c=contract, n=n, s=seed, b=control:
                             price_asian(m, c, n_paths=n * TIMING_RANDOMISATIONS, seed=s,
                                         method="geometric_cv" if b else "iid", control=b)))
                for name in CONSTRUCTIONS:
                    jobs.append((case_id, n, name + suffix,
                                 lambda m=model, c=contract, n=n, s=seed, b=control, k=name:
                                 price_asian_rqmc(m, c, n, TIMING_RANDOMISATIONS, s, k, control=b)))
    seconds = [[] for _ in jobs]
    order = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=(STREAMS["timings"],)))
    with nullcontext() if smoke or lock_held else bench_lock():  # smoke timings are thrown away
        for _, n, _, call in jobs:
            if n == 64:
                call()  # untimed: fills the direction-number cache
        for _ in range(1 if smoke else TIMING_REPEATS):
            for i in order.permutation(len(jobs)):
                start = time.perf_counter()
                jobs[i][3]()
                seconds[i].append(time.perf_counter() - start)
    return {"randomisations": TIMING_RANDOMISATIONS,
            "cells": [{"case_id": c, "n": n, "method": m, "seconds": s}
                      for (c, n, m, _), s in zip(jobs, seconds)]}


def save(path, name, call, hashes=SOURCE_SHA256):
    """Write name.json once; a failure is recorded beside it and retried on the next run."""
    target = path / f"{name}.json"
    if target.exists():
        print(f"skip {target}", flush=True)
        return
    record = provenance(hashes)
    start = time.perf_counter()
    try:
        result = call()
    except Exception:
        stamp = record["started_utc"].replace(":", "")
        (path / f"failure-{name}-{stamp}.json").write_text(
            json.dumps({"provenance": record, "error": traceback.format_exc()}, indent=1), encoding="utf-8")
        raise
    record["wall_seconds"] = time.perf_counter() - start
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"provenance": record, **result}, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(f"wrote {target} in {record['wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("accuracy", "coverage", "timings"))
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--output", type=Path, default=REPOSITORY / "results" / "rqmc-v1")
    parser.add_argument("--smoke", action="store_true", help="tiny grid to check the plumbing")
    parser.add_argument("--lock-held", action="store_true", help="timings: the caller already holds the bench lock")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.part == "timings":
        save(args.output, "timings", lambda: run_timings(args.smoke, args.lock_held))
        return
    run = run_accuracy if args.part == "accuracy" else run_coverage
    for case_id in args.cases:
        save(args.output, f"{args.part}-{case_id}", lambda: run(case_id, args.smoke))


if __name__ == "__main__":
    main()
