"""Error against wall-clock time for arithmetic Asian puts, every cost included.

    python benchmarks/frontier.py run --output DIR [--problems B-100 ...]
    python benchmarks/frontier.py table --output DIR
    python benchmarks/frontier.py targets --output DIR

One run prices one contract from nothing: exact means, pilot, simulation. Its time
is the sum, and the part spent before the evaluation paths is stored separately.
The error of a method at a budget is the root mean square over independent runs of
(estimate - deterministic reference). Runs of all methods and budgets are taken in a
random order fixed by a seed, so that slow drifts of the machine hit all alike.

Methods as in split_study.py. ``rqmc`` is smooth on Sobol' points
(mcpricing.smooth_qmc): 8 scrambled point sets that share the budget, and under Heston
the qe scheme in place of exact variances. ``recursion`` is the deterministic calculation at a
ladder of settings, each finer than the last; its error is measured against the
recorded reference, whose own accuracy is between 3e-12 and 3e-8.

All methods run in NumPy on one thread. Heston uses one variance step per month; the
time-stepping bias this leaves is part of the measured error.
Timings are only valid on a quiet machine. CPU seconds are stored too: their mean over the
runs does not count time spent waiting for a core. A single value is rounded to 1/64 s.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter, process_time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_study import BLOCK, METHODS as SIMULATIONS, Problem
from mcpricing.convolution import asian_put_reference
from mcpricing.heston_asian_reference import heston_asian_put_references
from mcpricing.smooth_qmc import price_asian_smooth_rqmc
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261229
PROBLEMS = {"monthly-K100": ("monthly-K100", 100.), "stress-52": ("stress-52", 100.), "B-100": ("B", 100.),
            "B-80": ("B", 80.), "C-100": ("C", 100.), "C-80": ("C", 80.)}
BUDGETS = tuple(2**k for k in (10, 12, 14, 16))
METHODS = (*SIMULATIONS, "rqmc")
POINT_SETS = 8
RUNS = 32                                                                # of each method at each budget
PILOT_BLOCKS = 4                                                         # 2^14 paths
RECURSION_RUNS = 5
GBM_LADDER = tuple(dict(points_per_sd=p, width=w) for p, w in ((1., 5.), (1.25, 6.), (1.5, 7.), (2., 8.), (3., 9.)))
HESTON_LADDER = tuple(dict(frequency=f, variance_nodes=n, half_range=r)
                      for f, n, r in ((50., 12, 2.), (100., 16, 2.5), (200., 24, 2.5), (400., 32, 3.), (800., 48, 3.5)))


def estimate(name, method, budget, run):
    """(price, standard error, seconds before the evaluation paths, all seconds)."""
    case, strike = PROBLEMS[name]
    seed = stable_seed(ROOT_SEED, name, method, budget, run, "evaluation")
    if method == "rqmc":
        problem = Problem(case, (strike,))
        start = perf_counter()
        result = price_asian_smooth_rqmc(problem.model, problem.contracts[0], budget//POINT_SETS, POINT_SETS, seed)
        return result.price, result.standard_error, None, perf_counter()-start
    rng = np.random.default_rng(seed)
    pilot = np.random.default_rng(stable_seed(ROOT_SEED, name, method, budget, run, "pilot"))
    start = perf_counter()
    problem = Problem(case, (strike,))
    beta = None
    if method in ("geometric", "three"):
        beta = problem.coefficients(pilot, PILOT_BLOCKS)[0, ("geometric", "three").index(method)]
    elif method in ("split", "smooth"):
        problem.known
    ready = perf_counter()
    count, total, squares = 0, 0.0, 0.0
    for first in range(0, budget, BLOCK):
        n = min(BLOCK, budget-first)
        means, sds, normals = problem.draw(n, rng)
        if method == "smooth":
            values = problem.smooth(means[0], sds[0], normals, 0)
        else:
            a, g = problem.averages(means[0], sds[0], normals)
            values = problem.split(a, g, 0) if method == "split" else problem.payoff(a, 0)
            if beta is not None:
                values = values-problem.controls(a, g, 0) @ beta
        if first == 0:
            centre = values.mean()                                       # keeps the squares small
        count, total, squares = count+n, total+(values-centre).sum(), squares+((values-centre)**2).sum()
    mean = total/count
    error = math.sqrt((squares/count-mean**2)/(count-1))
    end = perf_counter()
    return float(centre+mean), error, ready-start, end-start


def recursion(name, settings):
    case, strike = PROBLEMS[name]
    problem = Problem(case, (strike,))
    start = perf_counter()
    if problem.heston:
        price = heston_asian_put_references(problem.model, problem.times, (strike,), **settings).prices[0]
    else:
        price = asian_put_reference(problem.model, problem.contracts[0], **settings).price
    return price, 0.0, 0.0, perf_counter()-start


def run(name, folder):
    path = folder/f"frontier-{name}.json"
    if path.exists():
        return
    case, strike = PROBLEMS[name]
    reference = Problem(case, (strike,)).prices[0]
    ladder = HESTON_LADDER if case in "ABCD" else GBM_LADDER
    jobs = [(m, b, r) for m in METHODS for b in BUDGETS for r in range(RUNS)]
    jobs += [("recursion", i, r) for i in range(len(ladder)) for r in range(RECURSION_RUNS)]
    order = np.random.default_rng(stable_seed(ROOT_SEED, name, "order")).permutation(len(jobs))
    estimate(name, "smooth", BUDGETS[0], -1)                             # warm up, discarded
    rows, start = [], perf_counter()
    for i in order:
        method, budget, r = jobs[i]
        cpu = process_time()
        values = recursion(name, ladder[budget]) if method == "recursion" else estimate(name, method, budget, r)
        rows.append((method, budget, r, *values, process_time()-cpu))
    write_json(path, dict(problem=name, reference=reference, ladder=ladder, budgets=BUDGETS,
                          columns=("method", "budget", "run", "price", "standard_error", "setup_seconds", "seconds",
                                   "cpu_seconds"),
                          rows=rows, wall_seconds=perf_counter()-start, root_seed=ROOT_SEED,
                          command=recorded_command(), environment=environment_metadata()))
    print(f"{name} {perf_counter()-start:.0f}s", flush=True)


def summarise(record):
    """Per method and budget: runs, rmse with a bootstrap interval, median and quartile seconds."""
    rng, out = np.random.default_rng(1), []
    rows = record["rows"]
    for method in dict.fromkeys(r[0] for r in sorted(rows, key=lambda r: (*METHODS, "recursion").index(r[0]))):
        for budget in sorted({r[1] for r in rows if r[0] == method}):
            part = np.array([r[3:] for r in rows if r[0] == method and r[1] == budget], dtype=float)
            square = (part[:, 0]-record["reference"])**2
            means = square[rng.integers(0, len(square), (2000, len(square)))].mean(axis=1)
            low, high = np.sqrt(np.quantile(means, (.025, .975)))
            out.append(dict(problem=record["problem"], method=method, budget=budget, runs=len(part),
                            rmse=math.sqrt(square.mean()), rmse_low=float(low), rmse_high=float(high),
                            mean_standard_error=float(part[:, 1].mean()),
                            setup_seconds=float(np.median(part[:, 2])), seconds=float(np.median(part[:, 3])),
                            seconds_low=float(np.quantile(part[:, 3], .25)),
                            seconds_high=float(np.quantile(part[:, 3], .75)),
                            cpu_seconds=float(part[:, 4].mean())))
    return out


def time_to(summary, target):
    """Method -> (seconds to a root-mean-square error of target, whether that is inside the measured range).

    Simulations: the error is c/sqrt(paths) with c from all runs of the method, at least the smallest
    budget; beyond the largest budget the time after set-up grows in proportion to the paths. Sobol' points:
    interpolated between budgets, None when no budget is accurate enough. Recursion: the first
    setting that is accurate enough. A time-stepping bias near the target is not modelled.
    """
    out = {}
    for method in (*METHODS, "recursion"):
        part = [r for r in summary if r["method"] == method]
        budgets, seconds, errors = (np.array([r[k] for r in part]) for k in ("budget", "seconds", "rmse"))
        if method == "recursion":
            good = [(t, True) for t, e in zip(seconds, errors) if e <= target]
            out[method] = good[0] if good else None
        elif method == "rqmc":
            errors = np.minimum.accumulate(errors)
            out[method] = None if errors[-1] > target else (
                float(np.exp(np.interp(-math.log(target), -np.log(errors), np.log(seconds)))), True)
        else:
            paths = max(np.mean(budgets*errors**2)/target**2, budgets[0])
            if paths <= budgets[-1]:
                out[method] = float(np.exp(np.interp(math.log(paths), np.log(budgets), np.log(seconds)))), True
            else:
                setup = part[-1]["setup_seconds"]
                out[method] = setup+(seconds[-1]-setup)*paths/budgets[-1], False
    return out


def targets_table(records, targets=(1e-2, 1e-3, 1e-4, 1e-5)):
    """Markdown: seconds to each error; a value in brackets needs more paths than were run."""
    def cell(entry):
        if entry is None:
            return "not reached"
        text = f"{entry[0]:,.0f}" if entry[0] >= 99.5 else f"{entry[0]:.2g}"
        if entry[0] > 3600:
            text = "over 1 h"
        return text if entry[1] else f"({text})"
    print("| contract | error | " + " | ".join((*METHODS, "recursion")) + " |\n|" + "---|"*(len(METHODS)+3))
    for record in records:
        summary = summarise(record)
        for target in targets:
            print(f"| {record['problem']} | {target:.0e} | " + " | ".join(map(cell, time_to(summary, target).values())) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("run", "table", "targets"))
    parser.add_argument("--problems", nargs="+", choices=PROBLEMS, default=list(PROBLEMS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "run":
        for name in args.problems:
            run(name, args.output)
        return
    records = [json.loads((args.output/f"frontier-{name}.json").read_text(encoding="utf-8")) for name in args.problems]
    if args.stage == "targets":
        targets_table(records)
        return
    for record in records:
        for r in summarise(record):
            print(f"{r['problem']:13s} {r['method']:10s} {r['budget']:7d} rmse {r['rmse']:.2e} [{r['rmse_low']:.1e}, "
                  f"{r['rmse_high']:.1e}] se {r['mean_standard_error']:.1e} | {r['seconds']:.4f} s "
                  f"[{r['seconds_low']:.4f}, {r['seconds_high']:.4f}] setup {r['setup_seconds']:.4f} cpu {r['cpu_seconds']:.4f}")


if __name__ == "__main__":
    main()
