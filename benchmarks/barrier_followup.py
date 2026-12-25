"""Follow-up to results/barrier-greeks-v1 after the change of the inverse normal.

replay   repeats recorded trials of the two one-step-survival estimators on their recorded seeds.
         v1 drew truncated normals with Acklam's inverse (relative error 1.15e-9), the current
         code uses AS 241 (1e-15); on equal uniforms the difference of two estimates is the effect.
timings  interleaved seconds per call at 4,096 paths for the 32 contracts and all methods, and the
         cost of the new inverse on four contracts against the code of commit ce06683, which
         differs from the current module in the inverse only. Run it through the quiet-slot tool.
gains    variance per path (from the v1 trials, 40 repeats) times seconds (from timings).

    python benchmarks/barrier_followup.py replay --strike 100    (and 110, side by side)
    python benchmarks/barrier_followup.py timings
    python benchmarks/barrier_followup.py gains
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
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

V1, V2 = ROOT / "results" / "barrier-greeks-v1", ROOT / "results" / "barrier-greeks-v2"
MODEL = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
CASES = tuple((b, k, m) for b in (70, 80, 90, 95) for k in (100, 110) for m in (4, 12, 52, 252))
ESTIMATORS = dict(naive_pathwise="estimate_naive_pathwise", central_fd="estimate_central_fd",
                  likelihood_ratio="estimate_likelihood_ratio",
                  one_step_survival="estimate_one_step_survival", oss_conditional="estimate_oss_conditional")
SURVIVAL = ("one_step_survival", "oss_conditional")
METRICS = ("price", "delta", "vega")
PATHS, REPLAY_REPEATS, ROUNDS, TIMING_SEED = 4096, 8, 7, 20260601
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


def write(name, rows):
    V2.mkdir(parents=True, exist_ok=True)
    with open(V2 / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    git = lambda *a: subprocess.check_output(("git",) + a, cwd=ROOT, text=True).strip()
    sources = ("mcpricing/barrier.py", "mcpricing/qmc.py", "mcpricing/gbm.py", "benchmarks/barrier_followup.py")
    (V2 / f"{name}.json").write_text(json.dumps(dict(
        created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, commit=git("rev-parse", "HEAD"),
        modified_sources=git("status", "--porcelain", "--", *sources).splitlines(),
        source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources},
        python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        processor=platform.processor(), threads=os.environ["OPENBLAS_NUM_THREADS"], paths=PATHS,
        replay_repeats=REPLAY_REPEATS, timing_rounds=ROUNDS, timing_seed=TIMING_SEED,
        acklam_commit=ACKLAM_COMMIT), indent=2) + "\n", encoding="utf-8")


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
    write(f"replay-K{strike}", rows)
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


def timings():
    bumps = {r["case_id"]: dict(bump_spot=float(r["bump_spot"]), bump_vol=float(r["bump_vol"]))
             for r in read(V1 / "fd_pilots.csv") if int(r["target_budget"]) == PATHS}
    old = acklam_module()
    jobs = [(case, method, "AS 241", barrier) for case in CASES for method in ESTIMATORS]
    jobs += [(case, method, "Acklam", old) for case in ACKLAM_CASES for method in SURVIVAL]
    rng, rows = np.random.default_rng(TIMING_SEED), []
    contracts = {(case, module): contract(case, module) for case, _, _, module in jobs}
    for round_ in range(-1, ROUNDS):  # round -1 warms up on the short contracts and is not recorded
        for i in rng.permutation(len(jobs)):
            case, method, inverse, module = jobs[i]
            if round_ < 0 and case[2] > 12:
                continue
            extra = bumps[case_id(case)] if method == "central_fd" else {}
            call, c = getattr(module, ESTIMATORS[method]), contracts[case, module]
            start = time.perf_counter()
            call(MODEL, c, n_paths=PATHS, seed=TIMING_SEED + round_ + 1, **extra)
            seconds = time.perf_counter() - start
            if round_ >= 0:
                rows.append(dict(case_id=case_id(case), method=method, inverse=inverse, round=round_, seconds=seconds))
    write("timings", rows)
    print(f"{len(rows)} timings, {sum(r['seconds'] for r in rows):.0f} s")


def gains():
    seconds = {}
    for r in read(V2 / "timings.csv"):
        seconds.setdefault((r["case_id"], r["method"], r["inverse"]), []).append(float(r["seconds"]))
    seconds = {key: np.array(value) for key, value in seconds.items()}
    se2 = {}
    for t in read(V1 / "trials.csv"):
        for metric in METRICS:
            se2.setdefault((t["case_id"], t["method"], metric), []).append(PATHS * float(t[metric + "_se"]) ** 2)
    rows = []
    for case in map(case_id, CASES):
        for metric in ("delta", "vega"):
            for method in SURVIVAL:
                # Path variance: mean of 40 independent sample variances, with its standard error.
                a, b = (np.array(se2[case, name, metric]) for name in ("likelihood_ratio", method))
                ratio = a.mean() / b.mean()
                error = ratio * np.sqrt(sum(v.var(ddof=1) / len(v) / v.mean() ** 2 for v in (a, b)))
                t_lr, t_new = (seconds[case, name, "AS 241"] for name in ("likelihood_ratio", method))
                q1, cost, q3 = np.percentile(t_new / t_lr, (25, 50, 75))  # paired within a round
                rows.append(dict(
                    case_id=case, metric=metric, method=method, lr_path_variance=a.mean(), path_variance=b.mean(),
                    variance_ratio=ratio, variance_ratio_se=error, lr_median_seconds=np.median(t_lr),
                    median_seconds=np.median(t_new), cost_ratio=cost, cost_ratio_q1=q1, cost_ratio_q3=q3,
                    gain_per_second=ratio / cost, gain_per_second_se=error / cost,
                    gain_at_q3_cost=ratio / q3, gain_at_q1_cost=ratio / q1))
    write("gains", rows)
    for case in map(case_id, ACKLAM_CASES):
        for method in SURVIVAL:
            q = np.percentile(seconds[case, method, "AS 241"] / seconds[case, method, "Acklam"], (25, 50, 75))
            print(f"{case} {method}: seconds AS 241 / Acklam {q[1]:.3f} [{q[0]:.3f}, {q[2]:.3f}]")
    for metric in ("delta", "vega"):
        for method in SURVIVAL:
            g = [r["gain_per_second"] for r in rows if r["metric"] == metric and r["method"] == method]
            print(f"{metric} {method}: beats LR per second on {sum(x > 1 for x in g)}/32, median {np.median(g):.2f}, "
                  f"range {min(g):.2f} to {max(g):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("replay", "timings", "gains"))
    parser.add_argument("--strike", type=int, choices=(100, 110), default=100)
    args = parser.parse_args()
    replay(args.strike) if args.stage == "replay" else globals()[args.stage]()
