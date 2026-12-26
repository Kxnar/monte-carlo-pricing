"""Follow-up to results/barrier-greeks-v1 after the change of the inverse normal.

replay   repeats recorded trials of the two one-step-survival estimators on their recorded seeds.
         v1 drew truncated normals with Acklam's inverse (relative error 1.15e-9), the current
         code uses AS 241 (1e-15); on equal uniforms the difference of two estimates is the effect.
timings  seconds per call at 4,096 paths for the 32 contracts and all methods, in random order
         within each round, and the cost of the new inverse on four contracts against the code of
         commit ce06683, which differs from the current module in the inverse only. Records wall
         and CPU seconds: CPU time is what the call costs when other programs load the machine. It
         ticks at 1/64 s, so a measurement repeats the call for about 0.08 s and CPU seconds are
         averaged over all rounds. Run it through the quiet-slot tool.
gains    variance per path (from the v1 trials, 40 repeats) times seconds (from timings).

    python benchmarks/barrier_followup.py replay --strike 100    (and 110, side by side)
    python benchmarks/barrier_followup.py timings
    python benchmarks/barrier_followup.py gains
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mcpricing.barrier as barrier
from mcpricing.gbm import GBM
from mcpricing.workbench_common import recorded_command

V1, V2 = ROOT / "results" / "barrier-greeks-v1", ROOT / "results" / "barrier-greeks-v2"
MODEL = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
CASES = tuple((b, k, m) for b in (70, 80, 90, 95) for k in (100, 110) for m in (4, 12, 52, 252))
ESTIMATORS = dict(naive_pathwise="estimate_naive_pathwise", central_fd="estimate_central_fd",
                  likelihood_ratio="estimate_likelihood_ratio",
                  one_step_survival="estimate_one_step_survival", oss_conditional="estimate_oss_conditional")
SURVIVAL = ("one_step_survival", "oss_conditional")
METRICS = ("price", "delta", "vega")
PATHS, REPLAY_REPEATS, ROUNDS, TIMING_SEED, SECONDS_PER_MEASUREMENT = 4096, 8, 7, 20260601, 0.08
ACKLAM_COMMIT = "ce06683"
ACKLAM_CASES = ((70, 110, 12), (95, 110, 12), (70, 110, 252), (95, 110, 252))


def case_id(case):
    return "B{}_K{}_m{}".format(*case)


def contract(case, module=barrier):
    b, k, m = case
    return module.DownAndOutPut(float(k), float(b), tuple((i + 1) / m for i in range(m - 1)) + (1.0,), 1.0)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def git(*args):
    return subprocess.check_output(("git",) + args, cwd=ROOT, text=True).strip()


SOURCES = ("mcpricing/barrier.py", "mcpricing/qmc.py", "mcpricing/gbm.py", "benchmarks/barrier_followup.py")
PROVENANCE = dict(  # taken at the start, when the sources are the ones just imported
    commit=git("rev-parse", "HEAD"), modified_sources=git("status", "--porcelain", "--", *SOURCES).splitlines(),
    source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in SOURCES})


def write(folder, name, rows, **extra):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder / f"{name}.json").write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(), command=recorded_command(), **PROVENANCE,
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        processor=platform.processor(), threads=os.environ["OPENBLAS_NUM_THREADS"], paths=PATHS,
        **extra), indent=2) + "\n", encoding="utf-8")


def cpu_ticks():
    """Idle and total processor time of the whole machine since it started (Windows)."""
    idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
    ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(t) for t in (idle, kernel, user)))
    return np.array([idle.value, kernel.value + user.value], dtype=float)  # kernel includes idle


def replay(strike):
    rows = []
    for t in read(V1 / "trials.csv"):
        case = (int(float(t["barrier"])), int(float(t["strike"])), int(t["m"]))
        if t["method"] not in SURVIVAL or case[1] != strike or int(t["repeat"]) >= REPLAY_REPEATS:
            continue
        new = getattr(barrier, ESTIMATORS[t["method"]])(MODEL, contract(case), n_paths=PATHS, seed=int(t["seed"]))
        for metric in METRICS:
            old, se = float(t[metric]), float(t[metric + "_se"])
            shift = getattr(new, metric) - old
            rows.append(dict(case_id=t["case_id"], method=t["method"], repeat=t["repeat"], seed=t["seed"],
                             metric=metric, v1=old, v1_se=se, v2=getattr(new, metric), shift=shift,
                             shift_over_se=shift / se))
    write(V2, f"replay-K{strike}", rows, repeats=REPLAY_REPEATS)
    for metric in METRICS:
        part = [r for r in rows if r["metric"] == metric]
        print(f"K={strike} {metric}: {len(part)} trials, max |shift| {max(abs(r['shift']) for r in part):.2e}, "
              f"max |shift| / SE {max(abs(r['shift_over_se']) for r in part):.2e}")


def acklam_module():
    source = subprocess.check_output(("git", "show", f"{ACKLAM_COMMIT}:mcpricing/barrier.py"), cwd=ROOT)
    spec = importlib.util.spec_from_loader("mcpricing._barrier_acklam", loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(source, f"barrier.py@{ACKLAM_COMMIT}", "exec"), module.__dict__)
    return module


def timings(folder):
    bumps = {r["case_id"]: dict(bump_spot=float(r["bump_spot"]), bump_vol=float(r["bump_vol"]))
             for r in read(V1 / "fd_pilots.csv") if int(r["target_budget"]) == PATHS}
    v1_seconds = {(r["case_id"], r["method"]): float(r["median_seconds"]) for r in read(V1 / "timings.csv")}
    old = acklam_module()
    jobs = [(case, method, "AS 241", barrier) for case in CASES for method in ESTIMATORS]
    jobs += [(case, method, "Acklam", old) for case in ACKLAM_CASES for method in SURVIVAL]
    contracts = {(case, module): contract(case, module) for case, _, _, module in jobs}
    rng, rows, load = np.random.default_rng(TIMING_SEED), [], cpu_ticks()
    for round_ in range(-1, ROUNDS):  # round -1 warms up on the short contracts and is not recorded
        for i in rng.permutation(len(jobs)):
            case, method, inverse, module = jobs[i]
            if round_ < 0 and case[2] > 12:
                continue
            extra = bumps[case_id(case)] if method == "central_fd" else {}
            call, c = getattr(module, ESTIMATORS[method]), contracts[case, module]
            calls = math.ceil(SECONDS_PER_MEASUREMENT / v1_seconds[case_id(case), method])
            wall, cpu = time.perf_counter(), time.process_time()
            for _ in range(calls):
                call(MODEL, c, n_paths=PATHS, seed=TIMING_SEED + round_ + 1, **extra)
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            if round_ >= 0:
                rows.append(dict(case_id=case_id(case), method=method, inverse=inverse, round=round_,
                                 calls=calls, wall_seconds=wall / calls, cpu_seconds=cpu / calls))
    idle, total = cpu_ticks() - load
    write(folder, "timings", rows, rounds=ROUNDS, seed=TIMING_SEED, acklam_commit=ACKLAM_COMMIT,
          seconds_per_measurement=SECONDS_PER_MEASUREMENT, logical_processors=os.cpu_count(),
          machine_load_percent_during_run_including_this_process=round(100.0 * (1.0 - idle / total), 1))
    print(f"{len(rows)} timings, machine load {100.0 * (1.0 - idle / total):.0f}%")


def ratio_of_means(a, b):
    """mean(a) / mean(b) for independent samples, with its delta-method standard error."""
    ratio = a.mean() / b.mean()
    return ratio, ratio * math.sqrt(sum(v.var(ddof=1) / len(v) / v.mean() ** 2 for v in (a, b)))


def gains():
    wall, cpu = {}, {}
    for r in read(V2 / "timings.csv"):
        key = r["case_id"], r["method"], r["inverse"]
        wall.setdefault(key, []).append(float(r["wall_seconds"]))
        cpu.setdefault(key, []).append(float(r["cpu_seconds"]))

    def cost(top, bottom):
        """Ratio of mean CPU seconds, its standard error over rounds, quartiles of paired wall ratios."""
        quartiles = np.percentile(np.array(wall[top]) / np.array(wall[bottom]), (25, 50, 75))
        return (*ratio_of_means(np.array(cpu[top]), np.array(cpu[bottom])), *quartiles)

    path_variance = {}
    for t in read(V1 / "trials.csv"):
        for metric in METRICS:
            path_variance.setdefault((t["case_id"], t["method"], metric), []).append(
                PATHS * float(t[metric + "_se"]) ** 2)
    rows = []
    for case in map(case_id, CASES):
        for metric in ("delta", "vega"):
            for method in SURVIVAL:
                # Mean of 40 independent sample variances, with its standard error.
                a, b = (np.array(path_variance[case, name, metric]) for name in ("likelihood_ratio", method))
                ratio, error = ratio_of_means(a, b)
                keys = [(case, name, "AS 241") for name in (method, "likelihood_ratio")]
                cpu_ratio, cpu_error, q1, median, q3 = cost(*keys)
                gain = ratio / cpu_ratio
                rows.append(dict(
                    case_id=case, metric=metric, method=method, lr_path_variance=a.mean(),
                    path_variance=b.mean(), variance_ratio=ratio, variance_ratio_se=error,
                    cpu_seconds=np.mean(cpu[keys[0]]), lr_cpu_seconds=np.mean(cpu[keys[1]]),
                    cpu_cost_ratio=cpu_ratio, cpu_cost_ratio_se=cpu_error, wall_cost_ratio_q1=q1,
                    wall_cost_ratio_median=median, wall_cost_ratio_q3=q3, gain_per_cpu_second=gain,
                    gain_per_cpu_second_se=gain * math.hypot(error / ratio, cpu_error / cpu_ratio),
                    gain_per_wall_second=ratio / median))
    write(V2, "gains", rows)
    for case in map(case_id, ACKLAM_CASES):
        for method in SURVIVAL:
            ratio, error, q1, median, q3 = cost((case, method, "AS 241"), (case, method, "Acklam"))
            print(f"{case} {method}: AS 241 / Acklam CPU {ratio:.3f} +- {error:.3f}, "
                  f"wall {median:.3f} [{q1:.3f}, {q3:.3f}]")
    for metric in ("delta", "vega"):
        for method in SURVIVAL:
            part = [r for r in rows if r["metric"] == metric and r["method"] == method]
            g, se = (np.array([r[k] for r in part]) for k in ("gain_per_cpu_second", "gain_per_cpu_second_se"))
            print(f"{metric} {method}: gain per CPU second over LR median {np.median(g):.2f}, range {g.min():.2f} to "
                  f"{g.max():.2f}; more than two standard errors above 1 on {sum(g > 1 + 2 * se)}, below on "
                  f"{sum(g < 1 - 2 * se)}, undecided",
                  *(r["case_id"] for r, x, e in zip(part, g, se) if abs(x - 1) <= 2 * e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("replay", "timings", "gains"))
    parser.add_argument("--strike", type=int, choices=(100, 110), default=100)
    parser.add_argument("--output", type=Path, default=V2, help="folder for the timings")
    args = parser.parse_args()
    if args.stage == "replay":
        replay(args.strike)
    elif args.stage == "timings":
        timings(args.output)
    else:
        gains()
