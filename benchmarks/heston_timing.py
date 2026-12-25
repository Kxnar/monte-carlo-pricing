"""Seconds per path for the methods of heston_study.py, measured under the machine lock.

    python benchmarks/heston_timing.py --cases A B C D --output DIR

For every scheme and level, a block of paths is timed for the single grid and for the
coupled pair, payoff and all three controls included, one strike. Rounds visit all
combinations in turn, so a slow spell of the machine hits them alike. The time of a
plan is then sum N_l * (seconds per path on level l); ``whole_runs`` checks that
against complete runs of a few plans. One thread; pilots are not included.
"""
import argparse
import os
from pathlib import Path
import sys
from time import perf_counter, sleep, time
import numpy as np

from heston_study import LEVELS, METHODS, SCHEMES, Problem, configurations, seed
from mcpricing.mlmc import run_plan
from mcpricing.workbench_common import environment_metadata, write_json

LOCK = Path.home()/".cache"/"mcpricing"/"bench.lock"
BLOCK, ROUNDS = 4096, 7
WHOLE = [("euler-none", .02), ("euler-all", .002), ("qe-put", .002), ("qe-all", .001), ("exact-all", .001)]


class MachineLock:
    """A directory that only one benchmark can create; waits up to two hours."""
    def __enter__(self):
        give_up = time()+7200
        while True:
            try:
                LOCK.mkdir()
                return self
            except FileExistsError:
                if time() > give_up:
                    raise TimeoutError(f"{LOCK} is still held.") from None
                sleep(5)

    def __exit__(self, *error):
        LOCK.rmdir()


def quartiles(samples):
    return np.percentile(samples, [25, 50, 75])


def measure(case, folder):
    problem, all_rows = configurations(case, folder)
    strike = problem.strikes[len(problem.strikes)//2]
    combinations = [(s, coupled, l) for s in SCHEMES for coupled in (False, True)
                    for l in range(1 if coupled else 0, LEVELS)]
    samplers = {(s, c): problem.sampler(s, np.array([strike]), np.ones((1, 1, 3)), c)
                for s in SCHEMES for c in (False, True)}
    rng, blocks = seed("timing", case), {c: [] for c in combinations}
    with MachineLock():
        for _ in range(ROUNDS+1):                          # the first round only warms up
            for scheme, coupled, level in combinations:
                start = perf_counter()
                samplers[scheme, coupled](level, BLOCK, rng)
                blocks[scheme, coupled, level].append((perf_counter()-start)/BLOCK)
    per_path = [dict(scheme=s, coupled=c, level=l, seconds=quartiles(v[1:])) for (s, c, l), v in blocks.items()]

    rows = [r for r in all_rows if r["strike"] == strike and (r["method"], r["target"]) in WHOLE]
    seconds = {(r["method"], r["target"]): [] for r in rows}
    with MachineLock():
        for repeat in range(ROUNDS):
            for r in rows:
                scheme, _, single = METHODS[r["method"]]
                sampler = problem.sampler(scheme, np.array([strike]), r["coefficients"], not single)
                start = perf_counter()
                run_plan(sampler, r["plan"], problem.costs(scheme, not single), seed("whole", case, repeat))
                seconds[r["method"], r["target"]].append(perf_counter()-start)
    whole = [dict(method=m, target=t, strike=float(strike), seconds=quartiles(v)) for (m, t), v in seconds.items()]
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
