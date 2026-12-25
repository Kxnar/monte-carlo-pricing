"""Seconds per complete estimate: control and smoothed remainder, independent paths and scrambled points.

    python -m benchmarks.smooth_rqmc_timing [--output DIR] [--lock-held] [--smoke]

One estimate is 32 observations of n paths at one strike, single thread: normals (or Sobol' points,
scrambling and the inverse normal), paths, payoffs and averaging. The exactly known parts do not depend on n
and are timed apart. Every method uses the integrands of benchmarks.smooth_rqmc_study, so the times go with
the errors recorded there. Every repeat visits all jobs in a fresh random order.
"""
import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from benchmarks.rqmc_study import REPOSITORY, bench_lock, save, source_hashes
from benchmarks.smooth_rqmc_study import ACCURACY_R, HASHES, Problem, observations
from mcpricing.conditioning import gbm_known_part, heston_known_part

CASES, STRIKE = ("monthly-K100", "stress-52", "A", "B", "C"), 100.0
N, REPEATS = (1024, 8192), 9
HASHES = {**HASHES, **source_hashes(("benchmarks/smooth_rqmc_timing.py",))}


def jobs_for(case, sizes):
    problem = Problem(case, (STRIKE,))
    beta, known = problem.control_coefficients()[0], heston_known_part if problem.heston else gbm_known_part
    dimension, averages = problem.full()

    def control(z):
        a, g = averages(z)
        return [problem.put(STRIKE, a) - beta * (problem.put(STRIKE, g) - problem.geometric[0])]
    jobs = [(case, 0, "known part", "none", lambda: known(problem.model, problem.contracts[0]))]
    for n in sizes:
        for method, (d, integrand) in (("control", (dimension, control)), ("smooth-wide", problem.smooth())):
            for source in ("mc", "rqmc"):
                jobs.append((case, n, method, source, lambda n=n, d=d, f=integrand, s=source:
                             observations(s, d, f, n, ACCURACY_R, 1)))
    return jobs


def run(smoke, lock_held):
    jobs = [job for case in CASES for job in jobs_for(case, (64,) if smoke else N)]
    seconds, rng = [[] for _ in jobs], np.random.default_rng(0)
    with nullcontext() if smoke or lock_held else bench_lock():
        for job in jobs:
            job[4]()  # untimed
        for _ in range(1 if smoke else REPEATS):
            for i in rng.permutation(len(jobs)):
                start = time.perf_counter()
                jobs[i][4]()
                seconds[i].append(time.perf_counter() - start)
    return {"observations": ACCURACY_R, "strike": STRIKE,
            "cells": [{"case": c, "n": n, "method": m, "source": s, "seconds": t}
                      for (c, n, m, s, _), t in zip(jobs, seconds)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=REPOSITORY / "results" / "rqmc-smooth-v1")
    parser.add_argument("--smoke", action="store_true", help="tiny run to check the plumbing, no lock")
    parser.add_argument("--lock-held", action="store_true", help="the caller already holds the bench lock")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output, "timings", lambda: run(args.smoke, args.lock_held), HASHES)


if __name__ == "__main__":
    main()
