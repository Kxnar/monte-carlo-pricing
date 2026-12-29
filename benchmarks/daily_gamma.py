"""Fresh fixed-panel validation of daily gamma. See docs/DAILY_GAMMA.md."""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from benchmarks.barrier_backward import backward_check
from benchmarks.cycle_gamma import ROOT, SOURCES as PRIOR_SOURCES, TARGET_NS, hardware, sha
from benchmarks.cycle_report import call_stats, comparison
from benchmarks.first_shock import CHECKS, csv_data
from mcpricing import native
from mcpricing.barrier import DownAndOutPut, barrier_put_reference
from mcpricing.cycle_gamma import estimate_spot_gamma
from mcpricing.gbm import GBM

SOURCES = (*PRIOR_SOURCES, "docs/DAILY_GAMMA.md", "benchmarks/daily_gamma.py")
DATES = (21, 63, 126, 252, 504)
# Strike, barrier, volatility, rate, dividend yield
PROFILES = {
    "A": (86, 72, .14, .045, 0.),
    "B": (100, 65, .16, .01, .02),
    "C": (115, 78, .22, .03, .01),
    "D": (96, 91, .28, .02, .045),
    "E": (106, 99, .40, 0., .03),
    "F": (100, 99.5, .55, .05, .01),
}
GRID = tuple(itertools.product(DATES, PROFILES))
METHODS = ("integrated", "survival")
REPEATS, PILOTS, DRAWS = 60, 5, 10000
SETUP, EVAL, ORDER, BOOT = 6210000, 7210000, 8210000, 9210000
TOL = 1e-8


def contract(i):
    m, profile = GRID[i]
    strike, barrier, vol, rate, dividend = PROFILES[profile]
    return GBM(100., rate, dividend, vol), DownAndOutPut(
        strike, barrier, tuple(j / 252 for j in range(1, m+1)), m / 252)


def parameters(i):
    model, put = contract(i)
    return dict(case=i, dates=GRID[i][0], profile=GRID[i][1], spot=model.spot, strike=put.strike,
                barrier=put.barrier, volatility=model.volatility, rate=model.rate,
                dividend=model.dividend, maturity=put.maturity)


def reference(i):
    row = dict(**parameters(i), gamma=None, refinement=None, backward=None, change=None, failure="")
    try:
        pair = contract(i)
        ref = barrier_put_reference(*pair)
        coarse, fine = (backward_check(*pair, *setting)[2] for setting in CHECKS)
        if not all(map(math.isfinite, (ref.gamma, ref.refinement, coarse, fine))):
            raise ArithmeticError("Nonfinite reference")
        row.update(gamma=ref.gamma, refinement=ref.refinement, backward=fine, change=fine-coarse)
        if max(abs(fine-ref.gamma), abs(fine-coarse)) > TOL:
            row["failure"] = "Reference disagreement"
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        row["failure"] = f"{type(exc).__name__} {exc}"
    return row


def order():
    rng = np.random.Generator(np.random.PCG64(ORDER))
    for j in range(REPEATS):
        if j % 2 == 0:
            first = rng.integers(2, size=len(GRID)).tolist()
        for i in rng.permutation(len(GRID)).tolist():
            k = first[i] ^ (j % 2)
            yield i, k, j
            yield i, 1-k, j


def identity(i, k, j, base):
    return dict(case=i, method=METHODS[k], rep=j, seed=base + 1000*i + 100*k + j)


def measure(pair, i, k, j, n, base):
    row = dict(**identity(i, k, j, base), paths=n, wall_ns=None, cpu_ns=None, gamma=None,
               se=None, transitions=None, choices=None, words=None, failure="")
    try:
        cpu = time.thread_time_ns()
        start = time.perf_counter_ns()
        result = estimate_spot_gamma(*pair, n_paths=n, method=METHODS[k], seed=row["seed"])
        row["wall_ns"] = time.perf_counter_ns() - start
        row["cpu_ns"] = time.thread_time_ns() - cpu
        if not (math.isfinite(result.gamma) and math.isfinite(result.gamma_se) and result.gamma_se >= 0):
            raise ArithmeticError("Invalid gamma or standard error")
        row.update(gamma=result.gamma, se=result.gamma_se, transitions=result.transitions,
                   choices=result.integer_choices, words=result.random_words)
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        row["failure"] = f"{type(exc).__name__} {exc}"
    return row


def calibrate(call):
    """Use the same budget calculation for measured calls and archive verification."""
    counts = {}
    for i, (m, _) in enumerate(GRID):
        for k, method in enumerate(METHODS):
            n = 8192 if k == 0 else max(256, 65536 // m)
            for reps in (range(2), range(2, PILOTS+2)):
                rows = [call(i, k, j, n, SETUP) for j in reps]
                if not any(r["failure"] for r in rows):
                    times = [int(r["wall_ns"]) for r in rows]
                    elapsed = times[-1] if reps.start == 0 else float(np.median(times))
                    n = max(2, round(n * TARGET_NS / elapsed))
            counts[i, method] = n
    return counts


def checked_rows(pilots, runs):
    """Require the full stream, including every warm-up and probe."""
    setup = iter(pilots)

    def check(row, i, k, j, n, base):
        for key, expected in dict(**identity(i, k, j, base), paths=n).items():
            if str(row[key]) != str(expected):
                raise ValueError(f"Unexpected {key} for case {i}, method {k}, rep {j}")
        return row

    def pilot(*args):
        row = next(setup, None)
        if row is None:
            raise ValueError("Missing setup call")
        return check(row, *args)

    counts = calibrate(pilot)
    if next(setup, None) is not None:
        raise ValueError("Extra setup call")
    groups = {key: [] for key in counts}
    for row, (i, k, j) in zip(runs, order(), strict=True):
        key = i, METHODS[k]
        groups[key].append(check(row, i, k, j, counts[key], EVAL))
    return groups


def summarize(cases, pilots, runs):
    groups = checked_rows(pilots, runs)
    rng = np.random.Generator(np.random.PCG64(BOOT))
    stats, boot = {}, {}
    invalid = {int(r["case"]) for r in pilots if r["failure"]}
    for i, case in zip(range(len(GRID)), cases, strict=True):
        if any(str(case[key]) != str(value) for key, value in parameters(i).items()):
            raise ValueError(f"Incorrect contract {i}")
        if case["failure"]:
            invalid.add(i)
            continue
        indices = rng.integers(REPEATS, size=(DRAWS, REPEATS))
        for method in METHODS:
            key = i, method
            rows = groups[key]
            stat, boot[key] = call_stats(case, method, rows, indices)
            stat.update(cpu_rmse=None, backward_rmse=None, largest_share=None)
            if not stat["failed"]:
                values = np.array([float(r["gamma"]) for r in rows])
                squared = (values - float(case["gamma"]))**2
                if squared.sum() > 0:
                    stat["largest_share"] = squared.max() / squared.sum()
                stat["cpu_rmse"] = stat["rmse"] * math.sqrt(stat["cpu_ms"] * 1e6 / TARGET_NS)
                mse = np.mean((values - float(case["backward"]))**2)
                stat["backward_rmse"] = math.sqrt(mse * stat["mean_ms"] * 1e6 / TARGET_NS)
            stats[key] = stat

    def compare(name, m, ids):
        if invalid.intersection(ids):
            return dict(grid=name, dates=m, baseline="survival", cases=len(ids), status="incomplete",
                        raw_wins=None, raw_ratio=None, adjusted_wins=None, adjusted_ratio=None,
                        p025=None, p975=None, ties=None, losses=None, cpu_ratio=None, backward_ratio=None)
        row = comparison(name, m, ids, "survival", stats, boot)
        row.update(ties=None, losses=None, cpu_ratio=None, backward_ratio=None)
        if row["status"] == "ok":
            pairs = [(stats[i, "survival"], stats[i, "integrated"]) for i in ids]
            row["ties"] = sum(a["adjusted_rmse"] == b["adjusted_rmse"] for a, b in pairs)
            row["losses"] = len(ids) - row["ties"] - row["adjusted_wins"]
            for metric in ("cpu", "backward"):
                key = metric + "_rmse"
                if all(b[key] > 0 for _, b in pairs):
                    row[metric + "_ratio"] = np.median([a[key] / b[key] for a, b in pairs])
        return row

    comparisons = [compare("panel", "all", range(len(GRID)))]
    comparisons.extend(compare("maturity", m, [i for i, (d, _) in enumerate(GRID) if d == m]) for m in DATES)
    comparisons.extend(compare(profile, m, [i]) for i, (m, profile) in enumerate(GRID))
    return list(stats.values()), comparisons


def run(folder, cpu):
    if any(os.getenv(k) != "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")):
        raise ValueError("Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 before starting Python")
    if not sys.platform.startswith("linux") or cpu not in os.sched_getaffinity(0):
        raise ValueError("Select an available Linux logical CPU")
    os.sched_setaffinity(0, {cpu})
    sources = {src: sha(ROOT / src) for src in SOURCES}
    binary = sha(Path(native._require_native().__file__))
    machine = hardware(cpu)
    folder.mkdir(parents=True, exist_ok=False)
    print("Computing references", machine, flush=True)
    cases = [reference(i) for i in range(len(GRID))]
    (folder / "cases.csv").write_bytes(csv_data(cases))
    pairs = [contract(i) for i in range(len(GRID))]
    pilots = []

    def pilot(i, *args):
        pilots.append(measure(pairs[i], i, *args))
        return pilots[-1]

    print("Calibrating", flush=True)
    counts = calibrate(pilot)
    (folder / "pilots.csv.gz").write_bytes(gzip.compress(csv_data(pilots), mtime=0))
    start = datetime.now(timezone.utc).isoformat()
    runs = []
    for i, k, j in order():
        if len(runs) % (len(GRID) * len(METHODS) * 10) == 0:
            print(f"Round {j+1} of {REPEATS}", flush=True)
        runs.append(measure(pairs[i], i, k, j, counts[i, METHODS[k]], EVAL))
    end = datetime.now(timezone.utc).isoformat()
    (folder / "runs.csv.gz").write_bytes(gzip.compress(csv_data(runs), mtime=0))
    stats, comparisons = summarize(cases, pilots, runs)
    if stats:
        (folder / "summary.csv").write_bytes(csv_data(stats))
    (folder / "comparisons.csv").write_bytes(csv_data(comparisons))
    meta = dict(machine=machine, python=platform.python_version(), numpy=np.__version__,
                start_utc=start, end_utc=end, target_ns=TARGET_NS, repeats=REPEATS, methods=METHODS,
                pilots=PILOTS, omp_threads=1, openblas_threads=1, monitoring="j/252 for j=1,...,dates",
                rng="Philox4x32-10, 52-bit midpoints, AS 241",
                seed="base + 1000*case + 100*method_index + rep", setup_base=SETUP,
                evaluation_base=EVAL, order_pcg64=ORDER, bootstrap_pcg64=BOOT, bootstrap_draws=DRAWS,
                reference_failures=sum(bool(r["failure"]) for r in cases),
                pilot_failures=sum(bool(r["failure"]) for r in pilots),
                evaluation_failures=sum(bool(r["failure"]) for r in runs),
                backward_points_per_sd_and_bump=CHECKS, reference_tolerance=TOL,
                sha256=sources, binary_sha256=binary,
                data_sha256={f.name: sha(f) for f in sorted(folder.iterdir())})
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if any(sha(ROOT / src) != digest for src, digest in sources.items()):
        raise RuntimeError("Sources changed during evaluation")
    print(comparisons[0])


def read(folder, name):
    reader = gzip.open if name.endswith(".gz") else open
    with reader(folder / name, "rt", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def report(folder):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    for name, expected in meta["data_sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Data digest mismatch for {name}")
    stats, comparisons = summarize(*(read(folder, f) for f in ("cases.csv", "pilots.csv.gz", "runs.csv.gz")))
    print("Reference, setup and evaluation failures",
          meta["reference_failures"], meta["pilot_failures"], meta["evaluation_failures"])
    print(csv_data(comparisons).decode(), end="")
    for method in METHODS:
        rows = [r for r in stats if r["method"] == method]
        if len(rows) != len(GRID) or any(r["failed"] for r in rows) or meta["pilot_failures"]:
            print(method, "incomplete")
            continue
        print(method, "mean absolute error", np.mean([r["mae"] for r in rows]),
              "covered, wrong sign, zero, zero SE", [sum(r[k] for r in rows) for k in
                                                     ("covered", "wrong_sign", "zeros", "zero_se")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--cpu", type=int, required=True)
    runner.add_argument("--output", type=Path, required=True)
    commands.add_parser("report").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run(args.output, args.cpu)
    else:
        report(args.folder)
