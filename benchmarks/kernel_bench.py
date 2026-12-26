"""Time the compiled Asian kernel against NumPy and against an earlier build of itself.

Run from the repository root; finished output files are skipped, so a stopped run resumes:

    python -m benchmarks.kernel_bench run --output DIR [--baseline FILE.pyd] [--smoke]
    python -m benchmarks.kernel_bench table --output DIR

What is timed: one complete price and standard error, from the seed to the merged moments. The
pilot fit of the control is not included. All rows of a cell are timed in one process, once per
repeat, in a fresh random order; the table gives medians with quartiles. Wall-clock and CPU seconds
are both stored: on a busy machine the first include the time other programs run, the second do not,
though both suffer from shared caches and lower clock rates. The load is measured before each cell.
Ratios are of CPU time, except in the cell with several threads, where only the wall clock means something.
The machine-wide timing lock is the caller's business. ``numpy`` computes prices only, in blocks that fit
the cache, and is the fair comparison; ``reference`` is mcpricing.asian.price_asian, which computes vegas as well.

The cells smooth-* time conditioning.smoothed_remainder on given inputs: 4096 paths, GBM or one step of the
exact Heston scheme per month. ``direct`` is NumPy's algorithm (Newton steps and nodes, each over all fixings)
compiled, so ``numpy`` against ``direct`` is the gain from compiling and ``direct`` against ``kernel`` the gain
from the Taylor series. The cell estimate-12 is a whole Heston price from 65,536 paths with either remainder.
The cells qe-* time the qe variance scheme on given normals, 12 fixings and 1 or 4 steps between them, for the
default model and for one whose variance often reaches zero. integrand-* is the whole function that
smooth_qmc integrates, on 4096 points, with both parts compiled or neither.
"""
import argparse
import ctypes
from functools import cache
import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from unittest import mock

import numpy as np

from benchmarks.rqmc_study import REPOSITORY, save, source_hashes
from mcpricing import conditioning, native, smooth_qmc
from mcpricing.asian import _Moments, fit_control, geometric_put, price_asian
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston
from mcpricing.heston_paths import return_moments

MODEL = GBM(spot=100., rate=.03, dividend=.01, volatility=.2)
FIXINGS, PATHS, METHODS = (12, 52), (65536, 1048576), ("iid", "antithetic", "geometric_cv")
THREADS, SEED = (1, 2, 4, 6), 42
REPEATS, SHORT_REPEATS = 15, 61            # the latter for the cells of 4096 paths, a few milliseconds each
STAGES = ("uniforms", "normals", "exponentials")
HASHES = source_hashes(["benchmarks/kernel_bench.py", "mcpricing/native.py", "setup.py",
                        *(f"native/{p.name}" for p in sorted((REPOSITORY/"native").glob("*.[ch]pp")))])


def contract_with(fixings):
    return AsianPut(100., tuple((i+1)/fixings for i in range(fixings)), 1.)


def numpy_price(contract, n_paths, method, beta, known, block=8192):
    """Prices only, in place, one fixing at a time."""
    gaps = np.diff(contract.fixing_times, prepend=0.)
    drifts, vols = (MODEL.rate-MODEL.dividend-.5*MODEL.volatility**2)*gaps, MODEL.volatility*np.sqrt(gaps)
    discount, strike = math.exp(-MODEL.rate*contract.maturity), contract.strike*len(gaps)/MODEL.spot
    scale = discount*MODEL.spot/len(gaps)
    rng, moments = np.random.default_rng(SEED), _Moments()
    z, step = np.empty(block), np.empty(block)
    signs = (1, -1) if method == "antithetic" else (1,)
    observations = n_paths//len(signs)
    for start in range(0, observations, block):
        n = min(block, observations-start)
        z, step = z[:n], step[:n]
        logs, sums, log_sum = np.zeros((len(signs), n)), np.zeros((len(signs), n)), np.zeros(n)
        for drift, vol in zip(drifts, vols):
            rng.standard_normal(out=z)
            z *= vol
            for sign, x, total in zip(signs, logs, sums):
                x += drift
                np.add(x, z, out=x) if sign > 0 else np.subtract(x, z, out=x)
                np.exp(x, out=step)
                total += step
            if method == "geometric_cv":
                log_sum += logs[0]
        values = scale*np.maximum(strike-sums, 0).mean(axis=0)
        if method == "geometric_cv":
            geometric = discount*np.maximum(contract.strike-MODEL.spot*np.exp(log_sum/len(gaps)), 0)
            values -= beta*(geometric-known)
        moments.update(values)
    return moments.mean[0], math.sqrt(moments.covariance[0, 0]/moments.n)


def compiled(module, contract, n_paths, method, beta, known, threads=1, backend="auto"):
    return module.price_asian(MODEL.spot, MODEL.rate, MODEL.dividend, MODEL.volatility, contract.strike,
                              contract.maturity, contract.fixing_times, n_paths, SEED, method=method,
                              coefficient=beta, known_geometric=known, threads=threads, backend=backend)


def load_baseline(path):
    """An earlier build of mcpricing._native under another name, next to the current one."""
    spec = importlib.util.spec_from_file_location("baseline._native", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_ticks():
    """CPU time used by this process. time.process_time has steps of 16 ms on Windows, so count cycles there."""
    if sys.platform != "win32":
        return time.process_time_ns()
    cycles, kernel32 = ctypes.c_uint64(), ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.QueryProcessCycleTime(ctypes.c_void_p(kernel32.GetCurrentProcess()), ctypes.byref(cycles))
    return cycles.value


@cache
def ticks_per_second():
    """Measured over two CPU seconds, against which a step of 16 ms is below 1%."""
    ticks, seconds = cpu_ticks(), time.process_time()
    while time.process_time() < seconds+2:
        pass
    return (cpu_ticks()-ticks)/(time.process_time()-seconds)


def other_load():
    """Percentage of the processor in use before a cell starts, averaged over about three seconds."""
    if sys.platform != "win32":
        return None
    query = ("(1..3 | % { (Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter \"Name='_Total'\")"
             ".PercentProcessorTime; Start-Sleep 1 } | Measure-Object -Average).Average")
    result = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True)
    return round(float(result.stdout.strip().replace(",", ".")))


def timed(jobs, repeats):
    """Wall and CPU seconds of every job in every repeat, each repeat in a fresh random order."""
    order, wall, ticks = np.random.default_rng(0), {name: [] for name in jobs}, {name: [] for name in jobs}
    for call in jobs.values():
        call()
    rate = ticks_per_second()
    for _ in range(repeats):
        for name in order.permutation(list(jobs)):
            start, start_ticks = time.perf_counter(), cpu_ticks()
            jobs[name]()
            ticks[name].append(cpu_ticks()-start_ticks)
            wall[name].append(time.perf_counter()-start)
    return {"ticks_per_second": rate, "wall": wall,
            "cpu": {name: [t/rate for t in values] for name, values in ticks.items()}}


def smooth_inputs(model, times, n):
    rng, gaps = np.random.default_rng(SEED), np.diff(times, prepend=0.)[:, None]
    if isinstance(model, GBM):
        shape = len(gaps), n
        means = np.broadcast_to((model.rate-model.dividend-.5*model.volatility**2)*gaps, shape)
        sds = np.broadcast_to(model.volatility*np.sqrt(gaps), shape)
    else:
        means, sds = (np.array(x)[:, 0] for x in zip(*return_moments(model, times, (1,), n, rng, "exact")))
    return 100., 100., means, sds, rng.standard_normal(means.shape)


def smooth_cells(n):
    monthly, ten_years = (tuple(i/12 for i in range(1, m+1)) for m in (12, 120))
    weekly = tuple(i/52 for i in range(1, 53))
    for name, model, times in (("gbm-12", MODEL, monthly), ("gbm-52", MODEL, weekly),
                               ("heston-12", Heston(), monthly), ("heston-120", Heston(), ten_years)):
        args = smooth_inputs(model, times, n)
        compiled_remainder = native._ext.smoothed_remainder
        yield f"smooth-{name}", n*len(times), {
            "kernel": lambda a=args: compiled_remainder(*a, 1e-7),
            "scalar": lambda a=args: compiled_remainder(*a, 1e-7, backend="scalar"),
            "direct": lambda a=args: compiled_remainder(*a, 1e-7, series=False),
            "numpy": lambda a=args: conditioning.smoothed_remainder(*a)}

    def estimate(remainder):
        with mock.patch.object(conditioning, "smoothed_remainder", remainder):
            conditioning.price_heston_asian(Heston(), AsianPut(100., monthly, 1.), n_paths=16*n, seed=SEED)
    plain = conditioning.smoothed_remainder
    yield "estimate-12", 16*n*12, {"kernel": lambda: estimate(native.smoothed_remainder), "numpy": lambda: estimate(plain)}


def qe_cells(n):
    times = tuple(i/12 for i in range(1, 13))
    rough = Heston(rate=0., v0=.04, kappa=.5, theta=.04, xi=1., rho=-.9)
    for steps in (1, 4):
        normals = np.random.default_rng(SEED).standard_normal((12, steps, n))
        for name, model in (("default", Heston()), ("rough", rough)):
            args = (model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi, model.rho,
                    np.diff(times, prepend=0.), normals)
            yield f"qe-{name}-{steps}", n*12*steps, {
                "kernel": lambda a=args: native._ext.qe_moments(*a),
                "scalar": lambda a=args: native._ext.qe_moments(*a, backend="scalar"),
                "numpy": lambda m=model, z=normals: list(return_moments(m, times, (z.shape[1],), n, None, "qe", z))}
        model = Heston()
        dimension, plain = smooth_qmc.heston_remainder(model, times, (100.,), steps=steps)
        _, quick = smooth_qmc.heston_remainder(model, times, (100.,), steps=steps,
                                               moments=lambda z: native.qe_moments(model, times, z))
        points = np.random.default_rng(SEED).standard_normal((n, dimension))

        def compiled_integrand(f=quick, z=points):
            with mock.patch.object(smooth_qmc, "smoothed_remainder", native.smoothed_remainder):
                return f(z)
        yield f"integrand-{steps}", n*12*steps, {"kernel": compiled_integrand, "numpy": lambda f=plain, z=points: f(z)}


def cells(baseline, paths=PATHS):
    """Name, path-fixings and jobs of every cell of the grid."""
    for m in FIXINGS:
        contract = contract_with(m)
        fit, known = fit_control(MODEL, contract, pilot_paths=16384, seed=100+m), geometric_put(MODEL, contract)
        for n in paths:
            for method in METHODS:
                args = contract, n, method, fit.coefficient, known
                jobs = {"kernel": lambda a=args: compiled(native._ext, *a),
                        "scalar": lambda a=args: compiled(native._ext, *a, backend="scalar"),
                        "numpy": lambda a=args: numpy_price(*a),
                        "reference": lambda c=contract, n=n, k=method, f=fit: price_asian(
                            MODEL, c, n_paths=n, seed=SEED, method=k, control=f if k == "geometric_cv" else None)}
                if baseline:
                    jobs["baseline"] = lambda a=args: compiled(baseline, *a)
                yield f"price-{m}-{n}-{method}", n*m, jobs
    contract, n = contract_with(52), paths[-1]
    yield "threads-52", n*52, {f"{t} threads": lambda t=t: compiled(native._ext, contract, n, "iid", 0., 0., t)
                               for t in THREADS}
    yield from smooth_cells(paths[0]//16)
    yield from qe_cells(paths[0]//16)
    yield "stages-52", paths[0]*52, {
        **{name: lambda s=s: native._ext.benchmark_stage(s, paths[0], 52) for s, name in enumerate(STAGES)},
        "whole": lambda: compiled(native._ext, contract, paths[0], "iid", 0., 0.)}


def run(output, baseline, smoke):
    output.mkdir(parents=True, exist_ok=True)
    hashes = {**HASHES, **({"baseline build": source_hashes([baseline])[baseline]} if baseline else {})}
    machine = {"cpu": platform.processor(), "kernel": native.backend_info(), "numpy": np.__version__}
    short = "smooth-", "qe-", "integrand-"
    for name, size, jobs in cells(load_baseline(baseline) if baseline else None, (1024, 4096) if smoke else PATHS):
        save(output, name, lambda: {"machine": machine, "path_fixings": size, "load_percent": None if smoke else other_load(),
                                    **timed(jobs, 1 if smoke else SHORT_REPEATS if name.startswith(short) else REPEATS)}, hashes)


def table(output):
    print("| cell | load | method | CPU ns per path and fixing | wall ns | time / first row |\n|---|---:|---|---:|---:|---:|")
    for path in sorted(output.glob("*-*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        clock = record["wall" if path.stem.startswith("threads") else "cpu"]
        first = np.median(next(iter(clock.values())))
        for name, values in record["cpu"].items():
            cpu, wall = (np.percentile(x, (50, 25, 75))*1e9/record["path_fixings"] for x in (values, record["wall"][name]))
            print(f"| {path.stem} | {record['load_percent']}% | {name} | {cpu[0]:.2f} [{cpu[1]:.2f}, {cpu[2]:.2f}] "
                  f"| {wall[0]:.2f} [{wall[1]:.2f}, {wall[2]:.2f}] | {np.median(clock[name])/first:.2f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("run", "table"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="extension file of an earlier build")
    parser.add_argument("--smoke", action="store_true", help="few paths, one repeat, to check the plumbing")
    args = parser.parse_args()
    table(args.output) if args.part == "table" else run(args.output, args.baseline, args.smoke)


if __name__ == "__main__":
    main()
