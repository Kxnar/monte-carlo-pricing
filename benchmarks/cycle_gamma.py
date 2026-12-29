"""Pinned, interleaved gamma-only experiment. See docs/CYCLE_GAMMA.md."""

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from benchmarks import first_shock as original
from benchmarks.barrier_backward import backward_check
from mcpricing import native
from mcpricing.barrier import DownAndOutPut, barrier_put_reference
from mcpricing.cycle_gamma import estimate_spot_gamma
from mcpricing.gbm import GBM

ROOT = original.ROOT
ARCHIVE = "results/first-shock-v1/cases.csv"
SOURCES = (ARCHIVE, "docs/CYCLE_GAMMA.md", "benchmarks/cycle_gamma.py", "benchmarks/cycle_report.py",
           "benchmarks/first_shock.py", "benchmarks/barrier_backward.py", "setup.py", "native/bindings.cpp",
           "native/barrier_gamma.hpp", "native/inv_norm.hpp", "native/philox.hpp", "mcpricing/native.py",
           "mcpricing/gbm.py", "mcpricing/cycle_gamma.py", "mcpricing/barrier.py",
           "mcpricing/barrier_gamma.py", "mcpricing/quadrature.py")
EXTRA = tuple(itertools.product((82, 97), (.15, .35), (126, 504)))
GRID = original.GRID + EXTRA
METHODS = ("integrated", "cycles", "survival")
REPEATS = 60
TARGET_NS = 40_000_000
PILOTS = 5
SETUP_SEED, EVAL_SEED, ORDER_SEED, BOOT_SEED = 2100000, 3100000, 4100000, 5100000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contract(i):
    if i < len(original.GRID):
        return original.contract(i)
    barrier, volatility, dates = GRID[i]
    times = tuple(2*j/dates for j in range(1, dates+1))
    return GBM(100., .01, .02, volatility), DownAndOutPut(104., barrier, times, 2.)


def references():
    with (ROOT / ARCHIVE).open(encoding="utf-8") as stream:
        archived = list(csv.DictReader(stream))
    if len(archived) != len(original.GRID):
        raise ValueError("Incomplete original grid")
    cases = []
    for i, (barrier, vol, dates) in enumerate(GRID):
        model, put = contract(i)
        if i < len(archived):
            row = archived[i]
            if (int(row["case"]), float(row["barrier"]), float(row["volatility"]), int(row["dates"])) != (
                    i, barrier, vol, dates):
                raise ValueError("Original case order changed")
            gamma, refinement, backward, change = (float(row[k]) for k in (
                "gamma", "refinement", "gamma_backward", "gamma_backward_change"))
        else:
            ref = barrier_put_reference(model, put)
            gamma, refinement = ref.gamma, ref.refinement
            coarse, backward = (backward_check(model, put, *settings)[2] for settings in original.CHECKS)
            change = backward - coarse
        if not all(map(math.isfinite, (gamma, refinement, backward, change))):
            raise ArithmeticError(f"Nonfinite reference at case {i}")
        cases.append(dict(case=i, grid="original" if i < len(archived) else "extra", spot=model.spot,
                          strike=put.strike, rate=model.rate, dividend=model.dividend, maturity=put.maturity,
                          barrier=barrier, volatility=vol, dates=dates, gamma=gamma, refinement=refinement,
                          gamma_backward=backward, gamma_backward_change=change))
    return cases


def order():
    """Adjacent triplets, each of the six positions used once per six rounds."""
    rng = np.random.Generator(np.random.PCG64(ORDER_SEED))
    orders = list(itertools.permutations(range(len(METHODS))))
    for j in range(REPEATS):
        if j % len(orders) == 0:
            choices = [rng.permutation(len(orders)) for _ in GRID]
        for i in rng.permutation(len(GRID)).tolist():
            for k in orders[choices[i][j % len(orders)]]:
                yield i, k, j


def measure(pair, i, k, j, n, setup=False):
    method = METHODS[k]
    seed = (SETUP_SEED if setup else EVAL_SEED) + 1000*i + 100*k + j
    row = dict(case=i, method=method, rep=j, paths=n, seed=seed, wall_ns=None, cpu_ns=None,
               gamma=None, se=None, transitions=None, choices=None, words=None, failure="")
    try:
        cpu = time.thread_time_ns()
        start = time.perf_counter_ns()
        result = estimate_spot_gamma(*pair, n_paths=n, method=method, seed=seed)
        row["wall_ns"] = time.perf_counter_ns() - start
        row["cpu_ns"] = time.thread_time_ns() - cpu
        if not (math.isfinite(result.gamma) and math.isfinite(result.gamma_se)):
            raise ArithmeticError("Nonfinite estimate")
        row.update(gamma=result.gamma, se=result.gamma_se, transitions=result.transitions,
                   choices=result.integer_choices, words=result.random_words)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        row["failure"] = f"{type(exc).__name__} {exc}"
    return row


def calibrate(pair, i, k):
    # Only times are used. Warm-up, probe, then five identical-size pilot calls.
    n = 8192 if METHODS[k] != "survival" else max(256, 65536 // GRID[i][2])
    rows = [measure(pair, i, k, j, n, True) for j in range(2)]
    if any(r["failure"] for r in rows):
        return rows, n  # keep a finite fallback so failures are recorded on evaluation too
    pilot = max(2, round(n * TARGET_NS / rows[-1]["wall_ns"]))
    rows.extend(measure(pair, i, k, j+2, pilot, True) for j in range(PILOTS))
    if any(r["failure"] for r in rows):
        return rows, pilot
    median = float(np.median([r["wall_ns"] for r in rows[2:]]))
    return rows, max(2, round(pilot * TARGET_NS / median))


def hardware(cpu):
    info = Path("/proc/cpuinfo").read_text().split("\n\n")
    processor = next(row for row in info if row.splitlines() and row.splitlines()[0].split(":")[-1].strip() == str(cpu))
    fields = dict(line.split(": ", 1) for line in processor.splitlines() if ": " in line)
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    governor = base / "cpufreq/scaling_governor"
    return dict(cpu=cpu, siblings=(base / "topology/thread_siblings_list").read_text().strip(),
                governor=governor.read_text().strip() if governor.exists() else None,
                processor=next(v for k, v in fields.items() if k.strip() == "model name"),
                system=platform.platform(), compiler=native.backend_info()["compiler"])


def run(folder, cpu):
    from benchmarks.cycle_report import summarize
    if any(os.getenv(key) != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")):
        raise ValueError("Set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 before starting Python")
    if not sys.platform.startswith("linux") or cpu not in os.sched_getaffinity(0):
        raise ValueError("Select an available Linux logical CPU")
    os.sched_setaffinity(0, {cpu})
    folder.mkdir(parents=True, exist_ok=False)
    sources = {src: sha(ROOT / src) for src in SOURCES}
    machine = hardware(cpu)
    print("Computing references", machine, flush=True)
    cases = references()
    pairs = [contract(i) for i in range(len(GRID))]
    pilots, counts = [], {}
    print("Calibrating", flush=True)
    for i, pair in enumerate(pairs):
        for k in range(len(METHODS)):
            rows, counts[i, k] = calibrate(pair, i, k)
            pilots.extend(rows)
    start = datetime.now(timezone.utc).isoformat()
    runs = []
    for i, k, j in order():
        if len(runs) % (len(GRID) * len(METHODS) * 6) == 0:
            print(f"Round {j+1} of {REPEATS}", flush=True)
        runs.append(measure(pairs[i], i, k, j, counts[i, k]))
    end = datetime.now(timezone.utc).isoformat()
    files = {"cases.csv": original.csv_data(cases),
             "pilots.csv.gz": gzip.compress(original.csv_data(pilots), mtime=0),
             "runs.csv.gz": gzip.compress(original.csv_data(runs), mtime=0)}
    for filename, data in files.items():
        (folder / filename).write_bytes(data)
    summary, comparisons = summarize(cases, runs)
    for name, rows in (("summary.csv", summary), ("comparisons.csv", comparisons)):
        (folder / name).write_bytes(original.csv_data(rows))
    metadata = dict(machine=machine, python=platform.python_version(), numpy=np.__version__,
                    start_utc=start, end_utc=end, target_ns=TARGET_NS, repeats=REPEATS, methods=METHODS,
                    pilots=PILOTS, omp_threads=1, openblas_threads=1,
                    rng="Philox4x32-10, 52-bit midpoints, AS 241",
                    seed="base + 1000*case + 100*method_index + rep", setup_base=SETUP_SEED,
                    evaluation_base=EVAL_SEED, order_pcg64=ORDER_SEED, bootstrap_pcg64=BOOT_SEED,
                    pilot_failures=sum(bool(r["failure"]) for r in pilots),
                    evaluation_failures=sum(bool(r["failure"]) for r in runs),
                    backward_points_per_sd_and_bump=original.CHECKS,
                    sha256=sources, binary_sha256=sha(Path(native._require_native().__file__)),
                    data_sha256={f.name: sha(f) for f in sorted(folder.iterdir())})
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if any(sha(ROOT / src) != digest for src, digest in sources.items()):
        raise RuntimeError("Sources changed during evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--cpu", type=int, required=True, help="available Linux logical CPU")
    args = parser.parse_args()
    run(args.output, args.cpu)
