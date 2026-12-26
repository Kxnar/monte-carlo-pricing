"""Seconds per path for the methods of heston_study.py.

    python benchmarks/heston_timing.py --cases A B C D --output results/heston-mlmc-v1

For every scheme and level, blocks of paths are timed for the single grid and for the
coupled pair, payoff and all three controls included, one strike. The time of a plan
is then sum N_l * (seconds per path on level l); ``whole_runs`` checks that against
complete runs of a few plans. Rounds visit all combinations in turn, so a slow spell
of the machine hits them alike.

Wall-clock seconds are given as quartiles over the rounds. CPU seconds count only time
on a core, but the clock ticks at 1/64 s, so they are a mean over all rounds, and work
is repeated until a round lasts at least MINIMUM seconds. One thread. The timings are
only valid on a quiet machine; the caller has to arrange that.
"""
import argparse
import math
import os
from pathlib import Path
import sys
from time import perf_counter, process_time
import numpy as np

from heston_study import LEVELS, METHODS, SCHEMES, Problem, configurations, seed
from mcpricing.mlmc import run_plan
from mcpricing.workbench_common import environment_metadata, write_json

BLOCK, ROUNDS, MINIMUM = 4096, 7, 0.1
WHOLE = ("euler-none", "euler-all", "qe-put", "qe-all", "exact-all")
WHOLE_STEPS = 2e7                              # each at the tightest target that needs no more variance steps


def time_in_turn(tasks):
    """Task name -> quartiles of wall seconds and mean CPU seconds, each for one call."""
    repeats, wall, cpu = {}, {name: [] for name in tasks}, dict.fromkeys(tasks, 0.0)
    for name, task in tasks.items():
        task()                                             # warm up
        start = perf_counter()
        task()
        repeats[name] = max(1, math.ceil(MINIMUM/(perf_counter()-start)))
    for _ in range(ROUNDS):
        for name, task in tasks.items():
            start, cpu_start = perf_counter(), process_time()
            for _ in range(repeats[name]):
                task()
            wall[name].append((perf_counter()-start)/repeats[name])
            cpu[name] += (process_time()-cpu_start)/(repeats[name]*ROUNDS)
    return {name: dict(seconds=np.percentile(wall[name], [25, 50, 75]), cpu_seconds=cpu[name],
                       calls=repeats[name]*ROUNDS) for name in tasks}


def measure(case, folder):
    problem, all_rows = configurations(case, folder)
    strike = problem.strikes[len(problem.strikes)//2]
    rng, blocks, plans = seed("timing", case), {}, {}
    for scheme in SCHEMES:
        for coupled in (False, True):
            sampler = problem.sampler(scheme, np.array([strike]), np.ones((1, 1, 3)), coupled)
            for level in range(1 if coupled else 0, LEVELS):
                blocks[scheme, coupled, level] = lambda s=sampler, l=level: s(l, BLOCK, rng)
    for method in WHOLE:
        affordable = [r for r in all_rows if (r["method"], r["strike"]) == (method, strike)
                      and r["plan"].predicted_cost <= WHOLE_STEPS]
        if affordable:
            r = min(affordable, key=lambda r: r["target"])
            scheme, _, single = METHODS[r["method"]]
            sampler = problem.sampler(scheme, np.array([strike]), r["coefficients"], not single)
            costs = problem.costs(scheme, not single)
            plans[r["method"], r["target"]] = lambda s=sampler, p=r["plan"], c=costs: run_plan(s, p, c, rng)
    per_path = [dict(scheme=s, coupled=c, level=l, seconds=t["seconds"]/BLOCK, cpu_seconds=t["cpu_seconds"]/BLOCK,
                     calls=t["calls"]) for (s, c, l), t in time_in_turn(blocks).items()]
    whole = [dict(method=m, target=target, strike=float(strike), **t)
             for (m, target), t in time_in_turn(plans).items()]
    return dict(per_path=per_path, whole_runs=whole)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("Set OMP_NUM_THREADS=1 before timing.")
    for case in args.cases:
        path = args.output/f"timing-{case}.json"
        if path.exists():
            continue
        start = perf_counter()
        write_json(path, dict(case=case, block=BLOCK, rounds=ROUNDS, **measure(case, args.output),
                              command=" ".join(sys.argv), environment=environment_metadata()))
        print(f"timing {case} {perf_counter()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
