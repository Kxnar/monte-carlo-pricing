"""Benchmark study: Greeks for a discretely monitored down-and-out put under GBM.

Fixed experimental grid (32 contracts):
    S_0 = 100, sigma = 0.25, r = 0.03, q = 0.01, T = 1.0
    B in {70, 80, 90, 95}
    K in {100, 110}
    m in {4, 12, 52, 252} (uniform monitoring dates t_i = i / m)

Methods compared (all evaluated against the deterministic composite-GL reference):
    - naive_pathwise     (biased; omits barrier-crossing Dirac terms)
    - central_fd         (CRN central differences; bump sizes chosen on independent pilot)
    - likelihood_ratio   (unbiased score function; O(m) variance growth)
    - one_step_survival  (Glasserman & Staum, 2001; unbiased smooth pathwise)
    - oss_conditional    (OSS steps 1..m-1 + closed-form final step; unbiased)

Runtime note:
    Running all 5 pure-NumPy methods at budgets (2^12, 2^14, 2^16) across all
    32 cases x 40 repeats would exceed 10 minutes (pure-NumPy OSS/RB at m=252
    dominates wall time). Per protocol, the 32-case grid and 40 repeats are
    kept intact while reducing the full-grid budget list to (2^12,) = (4096,),
    paired with a dedicated 3-budget (2^12, 2^14, 2^16) scaling check on two
    representative contracts and a 40-repeat FD bump-size sweep at 2^14 paths.

Timing lock protocol:
    Only the dedicated interleaved timing pass acquires
    %USERPROFILE%\\.cache\\mcpricing\\bench.lock via atomic mkdir and releases it
    immediately in a finally block.
"""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

# Respect workspace thread ceiling before importing NumPy/matplotlib.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcpricing.barrier import (
    DownAndOutPut,
    barrier_put_reference,
    estimate_central_fd,
    estimate_likelihood_ratio,
    estimate_naive_pathwise,
    estimate_one_step_survival,
    estimate_oss_conditional,
    naive_pathwise_bias_reference,
    tune_central_fd,
)
from mcpricing.gbm import GBM


# Prespecified experimental grid fixed in code.
MODEL = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
MATURITY = 1.0
BARRIERS = (70.0, 80.0, 90.0, 95.0)
STRIKES = (100.0, 110.0)
MONITORING_COUNTS = (4, 12, 52, 252)
FULL_GRID_BUDGETS = (4096,)
SCALING_BUDGETS = (4096, 16384, 65536)
SCALING_CASES = (
    (90.0, 110.0, 12),
    (95.0, 110.0, 52),
)
REPEATS = 40
TIMING_ROUNDS = 7
FD_PILOT_PATHS = 8192
METHODS = (
    "naive_pathwise",
    "central_fd",
    "likelihood_ratio",
    "one_step_survival",
    "oss_conditional",
)

# Strictly separated root seeds for pilot, accuracy, timing, scaling and U-curve streams.
SEED_PILOT_ROOT = 20260101
SEED_ACCURACY_ROOT = 20260201
SEED_TIMING_ROOT = 20260301
SEED_SCALING_ROOT = 20260401
SEED_UCURVE_ROOT = 20260501

Z_95 = 1.959963984540054
LOCK_STALE_SECONDS = 1800


def _uniform_times(m):
    return tuple((i + 1) / m for i in range(m - 1)) + (MATURITY,)


def _case_id(barrier, strike, m):
    return f"B{int(barrier)}_K{int(strike)}_m{m}"


def _all_cases():
    cases = []
    for b in BARRIERS:
        for k in STRIKES:
            for m in MONITORING_COUNTS:
                cases.append((b, k, m, DownAndOutPut(k, b, _uniform_times(m), MATURITY)))
    return cases


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info():
    def _run(args):
        try:
            out = subprocess.check_output(args, cwd=ROOT, stderr=subprocess.DEVNULL)
            return out.decode("utf-8", errors="replace").strip()
        except Exception:
            return "unknown"

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _package_versions():
    versions = {"python": sys.version.split()[0], "numpy": np.__version__}
    for name in ("scipy", "matplotlib", "QuantLib"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[name] = None
    return versions


def _bench_lock_path():
    userprofile = os.environ.get("USERPROFILE") or str(Path.home())
    return Path(userprofile) / ".cache" / "mcpricing" / "bench.lock"


@contextmanager
def acquire_bench_lock():
    """Atomically acquire %USERPROFILE%\\.cache\\mcpricing\\bench.lock via mkdir."""
    lock_dir = _bench_lock_path()
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    while not acquired:
        try:
            os.mkdir(lock_dir)
            acquired = True
        except FileExistsError:
            try:
                age = time.time() - lock_dir.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > LOCK_STALE_SECONDS:
                print(
                    f"[lock] Removing stale bench.lock (age {age:.0f}s > {LOCK_STALE_SECONDS}s)",
                    flush=True,
                )
                try:
                    os.rmdir(lock_dir)
                except OSError:
                    time.sleep(2.0)
            else:
                time.sleep(2.0)
    try:
        yield lock_dir
    finally:
        try:
            os.rmdir(lock_dir)
        except OSError:
            pass


def _run_method(method, model, contract, n_paths, seed, pilot=None):
    if method == "naive_pathwise":
        return estimate_naive_pathwise(model, contract, n_paths=n_paths, seed=seed)
    if method == "central_fd":
        return estimate_central_fd(
            model,
            contract,
            n_paths=n_paths,
            seed=seed,
            bump_spot=pilot.bump_spot,
            bump_vol=pilot.bump_vol,
        )
    if method == "likelihood_ratio":
        return estimate_likelihood_ratio(model, contract, n_paths=n_paths, seed=seed)
    if method == "one_step_survival":
        return estimate_one_step_survival(model, contract, n_paths=n_paths, seed=seed)
    if method == "oss_conditional":
        return estimate_oss_conditional(model, contract, n_paths=n_paths, seed=seed)
    raise ValueError(f"Unknown method: {method}")


def _summarize_repeats(estimates, ref_val):
    vals = np.array([e[0] for e in estimates], dtype=float)
    ses = np.array([e[1] for e in estimates], dtype=float)
    n_rep = len(vals)
    mean = float(vals.mean())
    bias = mean - ref_val
    emp_var = float(vals.var(ddof=1))
    emp_sd = math.sqrt(emp_var)
    bias_se = emp_sd / math.sqrt(n_rep)
    bias_z = bias / bias_se if bias_se > 0.0 else float("nan")
    diffs = vals - ref_val
    rmse = float(math.sqrt(np.mean(diffs * diffs)))
    rms_se = float(math.sqrt(np.mean(ses * ses)))
    covered = np.abs(diffs) <= Z_95 * ses
    coverage = float(np.mean(covered))
    return dict(
        mean=mean,
        bias=bias,
        bias_se=bias_se,
        bias_z=bias_z,
        emp_sd=emp_sd,
        emp_var=emp_var,
        rms_reported_se=rms_se,
        rmse=rmse,
        coverage_95=coverage,
    )


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_rmse_vs_dates(summary_rows, out_path, metric, title, strike=110.0):
    """2x2 log-log plot of metric RMSE vs monitoring dates m across all 4 barriers."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), sharex=True)
    styles = {
        "naive_pathwise": ("#c0392b", "o", "--", "Naive pathwise (biased)"),
        "central_fd": ("#e67e22", "s", "-.", "Central FD (pilot-tuned CRN)"),
        "likelihood_ratio": ("#2980b9", "^", "-", "Likelihood ratio (score)"),
        "one_step_survival": ("#27ae60", "D", "-", "One-step survival (OSS)"),
        "oss_conditional": ("#8e44ad", "v", "-", "OSS + closed-form final step"),
    }
    for ax, barrier in zip(axes.flat, BARRIERS):
        for method in METHODS:
            pts = [
                r for r in summary_rows
                if r["barrier"] == barrier
                and r["strike"] == strike
                and r["budget"] == FULL_GRID_BUDGETS[0]
                and r["method"] == method
                and r["metric"] == metric
            ]
            pts.sort(key=lambda r: r["m"])
            xs = [r["m"] for r in pts]
            ys = [r["rmse"] for r in pts]
            color, marker, ls, label = styles[method]
            ax.loglog(xs, ys, color=color, marker=marker, linestyle=ls, linewidth=1.8, markersize=6, label=label)
        ax.set_title(f"Barrier B = {int(barrier)}, Strike K = {int(strike)}", fontsize=10.5)
        ax.set_xticks(MONITORING_COUNTS)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(True, which="both", linestyle=":", alpha=0.55)
        ax.set_ylabel(f"{metric.capitalize()} RMSE", fontsize=9.5)
    for ax in axes[1, :]:
        ax.set_xlabel("Monitoring dates m", fontsize=9.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True, fontsize=8.8)
    fig.suptitle(title, fontsize=12.5, y=0.97)
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.94))
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def _plot_fd_u_curve(u_rows, pilot_map, out_path):
    """Side-by-side U-shaped FD error vs bump size for Delta (spot) and Vega (vol)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    case_styles = [
        ("B80_K110_m12", "#2980b9", "o", "B=80, K=110, m=12"),
        ("B90_K110_m12", "#27ae60", "s", "B=90, K=110, m=12"),
        ("B95_K110_m52", "#c0392b", "^", "B=95, K=110, m=52"),
    ]

    for ax, metric, xlabel, title in [
        (axes[0], "delta", "Spot bump h_S", "Central-FD Delta error vs spot bump (n = 16,384)"),
        (axes[1], "vega", "Volatility bump h_sigma", "Central-FD Vega error vs vol bump (n = 16,384)"),
    ]:
        for cid, color, marker, label in case_styles:
            pts = [r for r in u_rows if r["case_id"] == cid and r["metric"] == metric]
            pts.sort(key=lambda r: r["bump"])
            hs = [r["bump"] for r in pts]
            rmses = [r["rmse"] for r in pts]
            biases = [abs(r["true_bias"]) for r in pts]
            ses = [r["emp_sd"] for r in pts]
            ax.loglog(hs, rmses, color=color, marker=marker, linewidth=2.0, markersize=5.5, label=f"{label} (RMSE)")
            ax.loglog(hs, biases, color=color, linestyle=":", linewidth=1.2, alpha=0.75)
            ax.loglog(hs, ses, color=color, linestyle="--", linewidth=1.2, alpha=0.65)
            if cid in pilot_map:
                h_pil = pilot_map[cid][0 if metric == "delta" else 1]
                ax.axvline(h_pil, color=color, linestyle="-.", linewidth=1.0, alpha=0.55)
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.set_ylabel("Absolute error / RMSE", fontsize=9.8)
        ax.set_title(title, fontsize=10.5)
        ax.grid(True, which="both", linestyle=":", alpha=0.55)
        ax.legend(fontsize=8.2, loc="best")

    fig.text(
        0.5,
        0.01,
        "Solid: measured 40-repeat RMSE; dashed: empirical SE (~h^{-1/2}); dotted: deterministic |bias| (~h^2); dash-dot vertical: pilot-selected h*.",
        ha="center",
        fontsize=8.3,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def run_study(out_dir, *, repeats=REPEATS, timing_rounds=TIMING_ROUNDS):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory {out_dir} already exists and is non-empty.")
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    cases = _all_cases()
    phase_times = {}

    # 1. Deterministic references and exact naive-pathwise boundary-bias references.
    print(f"[1/6] Computing deterministic references for {len(cases)} cases...", flush=True)
    t0 = time.perf_counter()
    ref_map = {}
    bias_ref_map = {}
    ref_rows = []
    for b, k, m, contract in cases:
        cid = _case_id(b, k, m)
        ref = barrier_put_reference(MODEL, contract)
        bref = naive_pathwise_bias_reference(MODEL, contract)
        ref_map[cid] = ref
        bias_ref_map[cid] = bref
        ref_rows.append(
            dict(
                case_id=cid,
                barrier=b,
                strike=k,
                m=m,
                price=ref.price,
                delta=ref.delta,
                gamma=ref.gamma,
                vega=ref.vega,
                survival_probability=ref.survival_probability,
                refinement=ref.refinement,
                grid_points=ref.grid_points,
                naive_expected_delta=bref.expected_naive_delta,
                naive_missing_delta=bref.missing_delta,
                naive_expected_vega=bref.expected_naive_vega,
                naive_missing_vega=bref.missing_vega,
                bias_ref_refinement=bref.refinement,
            )
        )
    phase_times["references"] = time.perf_counter() - t0
    _write_csv(out_dir / "references.csv", ref_rows, list(ref_rows[0].keys()))
    max_ref = max(r["refinement"] for r in ref_rows)
    print(f"      Done in {phase_times['references']:.2f}s (max refinement = {max_ref:.3e})", flush=True)

    # 2. Independent pilot selection of central-FD bumps (strictly separate seed stream).
    print("[2/6] Running independent central-FD bump pilots...", flush=True)
    t0 = time.perf_counter()
    pilot_map = {}  # (cid, budget) -> (FDBumpPilot, elapsed_s)
    pilot_rows = []
    pilot_idx = 0
    for b, k, m, contract in cases:
        cid = _case_id(b, k, m)
        for budget in FULL_GRID_BUDGETS:
            pseed = SEED_PILOT_ROOT + pilot_idx
            pilot_idx += 1
            tp0 = time.perf_counter()
            pil = tune_central_fd(
                MODEL, contract, target_paths=budget, pilot_paths=FD_PILOT_PATHS, seed=pseed
            )
            p_sec = time.perf_counter() - tp0
            pilot_map[(cid, budget)] = (pil, p_sec)
            pilot_rows.append(
                dict(
                    case_id=cid,
                    barrier=b,
                    strike=k,
                    m=m,
                    target_budget=budget,
                    pilot_paths=pil.pilot_paths,
                    pilot_seed=pil.seed,
                    bump_spot=pil.bump_spot,
                    bump_vol=pil.bump_vol,
                    pilot_seconds=p_sec,
                )
            )
    # Also tune pilots for the scaling cases at 16384 and 65536 and for the U-curve cases at 16384.
    extra_pilot_targets = set()
    for b, k, m in SCALING_CASES:
        for budget in SCALING_BUDGETS:
            extra_pilot_targets.add((b, k, m, budget))
    for b, k, m in ((80.0, 110.0, 12), (90.0, 110.0, 12), (95.0, 110.0, 52)):
        extra_pilot_targets.add((b, k, m, 16384))
    for b, k, m, budget in sorted(extra_pilot_targets):
        cid = _case_id(b, k, m)
        if (cid, budget) in pilot_map:
            continue
        contract = DownAndOutPut(k, b, _uniform_times(m), MATURITY)
        pseed = SEED_PILOT_ROOT + pilot_idx
        pilot_idx += 1
        tp0 = time.perf_counter()
        pil = tune_central_fd(
            MODEL, contract, target_paths=budget, pilot_paths=FD_PILOT_PATHS, seed=pseed
        )
        p_sec = time.perf_counter() - tp0
        pilot_map[(cid, budget)] = (pil, p_sec)
        pilot_rows.append(
            dict(
                case_id=cid,
                barrier=b,
                strike=k,
                m=m,
                target_budget=budget,
                pilot_paths=pil.pilot_paths,
                pilot_seed=pil.seed,
                bump_spot=pil.bump_spot,
                bump_vol=pil.bump_vol,
                pilot_seconds=p_sec,
            )
        )
    phase_times["fd_pilots"] = time.perf_counter() - t0
    _write_csv(out_dir / "fd_pilots.csv", pilot_rows, list(pilot_rows[0].keys()))
    print(f"      Done in {phase_times['fd_pilots']:.2f}s ({len(pilot_rows)} frozen pilots)", flush=True)

    # 3. Full 32-case x 40-repeat accuracy evaluation (unlocked; timing is separate).
    print(
        f"[3/6] Running accuracy study: {len(cases)} cases x {len(FULL_GRID_BUDGETS)} budget(s) x {len(METHODS)} methods x {repeats} repeats...",
        flush=True,
    )
    t0 = time.perf_counter()
    acc_store = {}  # (cid, budget, method) -> dict(price=[], delta=[], vega=[])
    trial_rows = []
    eval_seed_counter = 0
    for c_idx, (b, k, m, contract) in enumerate(cases):
        cid = _case_id(b, k, m)
        for budget in FULL_GRID_BUDGETS:
            pil = pilot_map[(cid, budget)][0]
            for method in METHODS:
                bucket = {"price": [], "delta": [], "vega": []}
                for rep in range(repeats):
                    seed = SEED_ACCURACY_ROOT + eval_seed_counter
                    eval_seed_counter += 1
                    est = _run_method(method, MODEL, contract, budget, seed, pilot=pil)
                    bucket["price"].append((est.price, est.price_se))
                    bucket["delta"].append((est.delta, est.delta_se))
                    bucket["vega"].append((est.vega, est.vega_se))
                    trial_rows.append(
                        dict(
                            case_id=cid,
                            barrier=b,
                            strike=k,
                            m=m,
                            budget=budget,
                            method=method,
                            repeat=rep,
                            seed=seed,
                            price=est.price,
                            price_se=est.price_se,
                            delta=est.delta,
                            delta_se=est.delta_se,
                            vega=est.vega,
                            vega_se=est.vega_se,
                            bump_spot=est.bump_spot,
                            bump_vol=est.bump_vol,
                        )
                    )
                acc_store[(cid, budget, method)] = bucket
        if (c_idx + 1) % 8 == 0:
            print(f"      Completed {c_idx + 1}/{len(cases)} cases ({time.perf_counter() - t0:.1f}s)", flush=True)
    phase_times["accuracy_grid"] = time.perf_counter() - t0
    _write_csv(out_dir / "trials.csv", trial_rows, list(trial_rows[0].keys()))
    print(f"      Done in {phase_times['accuracy_grid']:.2f}s ({len(trial_rows)} trial rows)", flush=True)

    # 4. Dedicated interleaved timing pass under bench.lock (median + quartiles).
    print(
        f"[4/6] Acquiring bench.lock for interleaved timing ({len(cases)} cases x {timing_rounds} rounds)...",
        flush=True,
    )
    t0 = time.perf_counter()
    timing_samples = {( _case_id(b, k, m), FULL_GRID_BUDGETS[0], meth ): [] for b, k, m, _ in cases for meth in METHODS}
    timing_rng = np.random.default_rng(SEED_TIMING_ROOT)
    timing_seed_counter = 0
    with acquire_bench_lock():
        t_lock = time.perf_counter()
        # Brief warm-up (untimed) to populate caches and JIT/BLAS state.
        _ = estimate_one_step_survival(MODEL, cases[0][3], n_paths=1024, seed=SEED_TIMING_ROOT - 1)
        for rnd in range(timing_rounds):
            for b, k, m, contract in cases:
                cid = _case_id(b, k, m)
                budget = FULL_GRID_BUDGETS[0]
                pil = pilot_map[(cid, budget)][0]
                order = list(METHODS)
                timing_rng.shuffle(order)
                for method in order:
                    seed = SEED_TIMING_ROOT + 10000 + timing_seed_counter
                    timing_seed_counter += 1
                    ts0 = time.perf_counter()
                    _ = _run_method(method, MODEL, contract, budget, seed, pilot=pil)
                    elapsed = time.perf_counter() - ts0
                    timing_samples[(cid, budget, method)].append(elapsed)
        phase_times["bench_lock_held"] = time.perf_counter() - t_lock
    phase_times["timings_total"] = time.perf_counter() - t0
    print(
        f"      Released bench.lock (held {phase_times['bench_lock_held']:.2f}s)",
        flush=True,
    )

    timing_stats = {}
    timing_rows = []
    for (cid, budget, method), arr in timing_samples.items():
        a = np.array(arr, dtype=float)
        q1, med, q3 = (float(x) for x in np.percentile(a, [25.0, 50.0, 75.0]))
        timing_stats[(cid, budget, method)] = (med, q1, q3)
        timing_rows.append(
            dict(
                case_id=cid,
                budget=budget,
                method=method,
                rounds=len(arr),
                median_seconds=med,
                q1_seconds=q1,
                q3_seconds=q3,
                min_seconds=float(a.min()),
                max_seconds=float(a.max()),
            )
        )
    _write_csv(out_dir / "timings.csv", timing_rows, list(timing_rows[0].keys()))

    # Build main summary table combining accuracy, references and timing.
    summary_rows = []
    for b, k, m, _ in cases:
        cid = _case_id(b, k, m)
        ref = ref_map[cid]
        bref = bias_ref_map[cid]
        for budget in FULL_GRID_BUDGETS:
            pil, pil_sec = pilot_map[(cid, budget)]
            for method in METHODS:
                med_s, q1_s, q3_s = timing_stats[(cid, budget, method)]
                bucket = acc_store[(cid, budget, method)]
                for metric, ref_val, pred_bias in [
                    ("price", ref.price, 0.0),
                    ("delta", ref.delta, -bref.missing_delta if method == "naive_pathwise" else 0.0),
                    ("vega", ref.vega, -bref.missing_vega if method == "naive_pathwise" else 0.0),
                ]:
                    st = _summarize_repeats(bucket[metric], ref_val)
                    var_x_sec = st["emp_var"] * med_s
                    mse_x_sec = (st["rmse"] ** 2) * med_s
                    formula_z = (
                        (st["bias"] - pred_bias) / st["bias_se"]
                        if method == "naive_pathwise" and metric != "price" and st["bias_se"] > 0.0
                        else None
                    )
                    summary_rows.append(
                        dict(
                            case_id=cid,
                            barrier=b,
                            strike=k,
                            m=m,
                            budget=budget,
                            method=method,
                            metric=metric,
                            reference=ref_val,
                            mean=st["mean"],
                            bias=st["bias"],
                            bias_se=st["bias_se"],
                            bias_z=st["bias_z"],
                            emp_sd=st["emp_sd"],
                            emp_var=st["emp_var"],
                            rms_reported_se=st["rms_reported_se"],
                            rmse=st["rmse"],
                            coverage_95=st["coverage_95"],
                            median_seconds=med_s,
                            q1_seconds=q1_s,
                            q3_seconds=q3_s,
                            var_times_sec=var_x_sec,
                            mse_times_sec=mse_x_sec,
                            predicted_bias=pred_bias if method == "naive_pathwise" else None,
                            bias_formula_z=formula_z,
                            bump_spot=pil.bump_spot if method == "central_fd" else None,
                            bump_vol=pil.bump_vol if method == "central_fd" else None,
                            pilot_seconds=pil_sec if method == "central_fd" else 0.0,
                        )
                    )
    _write_csv(out_dir / "summary.csv", summary_rows, list(summary_rows[0].keys()))

    # 5. Focused 3-budget scaling study (2^12, 2^14, 2^16) on representative contracts.
    print("[5/6] Running 3-budget scaling check (2^12, 2^14, 2^16) on 2 representative cases...", flush=True)
    t0 = time.perf_counter()
    scaling_rows = []
    sc_seed_counter = 0
    for b, k, m in SCALING_CASES:
        cid = _case_id(b, k, m)
        contract = DownAndOutPut(k, b, _uniform_times(m), MATURITY)
        ref = ref_map[cid]
        for budget in SCALING_BUDGETS:
            pil = pilot_map[(cid, budget)][0]
            for method in METHODS:
                if budget in FULL_GRID_BUDGETS:
                    bucket = acc_store[(cid, budget, method)]
                else:
                    bucket = {"price": [], "delta": [], "vega": []}
                    for _ in range(repeats):
                        seed = SEED_SCALING_ROOT + sc_seed_counter
                        sc_seed_counter += 1
                        est = _run_method(method, MODEL, contract, budget, seed, pilot=pil)
                        bucket["price"].append((est.price, est.price_se))
                        bucket["delta"].append((est.delta, est.delta_se))
                        bucket["vega"].append((est.vega, est.vega_se))
                for metric, ref_val in [("price", ref.price), ("delta", ref.delta), ("vega", ref.vega)]:
                    st = _summarize_repeats(bucket[metric], ref_val)
                    scaling_rows.append(
                        dict(
                            case_id=cid,
                            barrier=b,
                            strike=k,
                            m=m,
                            budget=budget,
                            method=method,
                            metric=metric,
                            reference=ref_val,
                            bias=st["bias"],
                            bias_se=st["bias_se"],
                            emp_sd=st["emp_sd"],
                            rmse=st["rmse"],
                            coverage_95=st["coverage_95"],
                            bump_spot=pil.bump_spot if method == "central_fd" else None,
                            bump_vol=pil.bump_vol if method == "central_fd" else None,
                        )
                    )
    phase_times["budget_scaling"] = time.perf_counter() - t0
    _write_csv(out_dir / "budget_scaling.csv", scaling_rows, list(scaling_rows[0].keys()))
    print(f"      Done in {phase_times['budget_scaling']:.2f}s", flush=True)

    # 6. Dedicated 40-repeat FD bump-size U-curve sweep at n = 16,384.
    print("[6/6] Running 40-repeat FD bump-size U-curve sweep (n = 16,384) and generating SVGs...", flush=True)
    t0 = time.perf_counter()
    u_cases = [
        (80.0, 110.0, 12, (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0, 16.0)),
        (90.0, 110.0, 12, (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 6.5, 8.0)),
        (95.0, 110.0, 52, (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 4.5)),
    ]
    vol_bumps = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.07, 0.10)
    u_budget = 16384
    u_rows = []
    u_seed = SEED_UCURVE_ROOT
    for b, k, m, spot_bumps in u_cases:
        cid = _case_id(b, k, m)
        contract = DownAndOutPut(k, b, _uniform_times(m), MATURITY)
        ref = ref_map[cid]
        # Spot bump sweep (delta)
        for h in spot_bumps:
            p_up = barrier_put_reference(GBM(MODEL.spot + h, MODEL.rate, MODEL.dividend, MODEL.volatility), contract).price
            p_dn = barrier_put_reference(GBM(MODEL.spot - h, MODEL.rate, MODEL.dividend, MODEL.volatility), contract).price
            true_bias = (p_up - p_dn) / (2.0 * h) - ref.delta
            ests = []
            for _ in range(repeats):
                est = estimate_central_fd(MODEL, contract, n_paths=u_budget, seed=u_seed, bump_spot=h, bump_vol=0.02)
                u_seed += 1
                ests.append((est.delta, est.delta_se))
            st = _summarize_repeats(ests, ref.delta)
            u_rows.append(
                dict(
                    case_id=cid,
                    barrier=b,
                    strike=k,
                    m=m,
                    budget=u_budget,
                    metric="delta",
                    bump=h,
                    reference=ref.delta,
                    true_bias=true_bias,
                    measured_bias=st["bias"],
                    bias_se=st["bias_se"],
                    emp_sd=st["emp_sd"],
                    rmse=st["rmse"],
                    coverage_95=st["coverage_95"],
                    h_times_path_var=h * (st["emp_var"] * u_budget),
                )
            )
        # Vol bump sweep (vega)
        for hv in vol_bumps:
            p_up = barrier_put_reference(GBM(MODEL.spot, MODEL.rate, MODEL.dividend, MODEL.volatility + hv), contract).price
            p_dn = barrier_put_reference(GBM(MODEL.spot, MODEL.rate, MODEL.dividend, MODEL.volatility - hv), contract).price
            true_bias = (p_up - p_dn) / (2.0 * hv) - ref.vega
            ests = []
            for _ in range(repeats):
                est = estimate_central_fd(MODEL, contract, n_paths=u_budget, seed=u_seed, bump_spot=2.0, bump_vol=hv)
                u_seed += 1
                ests.append((est.vega, est.vega_se))
            st = _summarize_repeats(ests, ref.vega)
            u_rows.append(
                dict(
                    case_id=cid,
                    barrier=b,
                    strike=k,
                    m=m,
                    budget=u_budget,
                    metric="vega",
                    bump=hv,
                    reference=ref.vega,
                    true_bias=true_bias,
                    measured_bias=st["bias"],
                    bias_se=st["bias_se"],
                    emp_sd=st["emp_sd"],
                    rmse=st["rmse"],
                    coverage_95=st["coverage_95"],
                    h_times_path_var=hv * (st["emp_var"] * u_budget),
                )
            )
    _write_csv(out_dir / "fd_u_curve.csv", u_rows, list(u_rows[0].keys()))

    # Generate required SVG plots.
    _plot_rmse_vs_dates(
        summary_rows,
        out_dir / "delta-rmse-vs-dates.svg",
        metric="delta",
        title="Down-and-out put Delta RMSE vs monitoring dates (n = 4,096 paths, 40 repeats)",
        strike=110.0,
    )
    _plot_rmse_vs_dates(
        summary_rows,
        out_dir / "vega-rmse-vs-dates.svg",
        metric="vega",
        title="Down-and-out put Vega RMSE vs monitoring dates (n = 4,096 paths, 40 repeats)",
        strike=110.0,
    )
    u_pilot_map = {
        _case_id(b, k, m): (pilot_map[(_case_id(b, k, m), u_budget)][0].bump_spot, pilot_map[(_case_id(b, k, m), u_budget)][0].bump_vol)
        for b, k, m, _ in u_cases
    }
    _plot_fd_u_curve(u_rows, u_pilot_map, out_dir / "fd-error-vs-bump.svg")
    phase_times["fd_u_curve_and_plots"] = time.perf_counter() - t0
    phase_times["total_wall"] = time.perf_counter() - t_start

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "git": _git_info(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
        "versions": _package_versions(),
        "source_hashes_sha256": {
            "mcpricing/barrier.py": _sha256(ROOT / "mcpricing" / "barrier.py"),
            "mcpricing/gbm.py": _sha256(ROOT / "mcpricing" / "gbm.py"),
            "mcpricing/quadrature.py": _sha256(ROOT / "mcpricing" / "quadrature.py"),
            "benchmarks/barrier_study.py": _sha256(ROOT / "benchmarks" / "barrier_study.py"),
        },
        "parameters": {
            "model": {
                "spot": MODEL.spot,
                "rate": MODEL.rate,
                "dividend": MODEL.dividend,
                "volatility": MODEL.volatility,
            },
            "maturity": MATURITY,
            "barriers": list(BARRIERS),
            "strikes": list(STRIKES),
            "monitoring_counts": list(MONITORING_COUNTS),
            "full_grid_budgets": list(FULL_GRID_BUDGETS),
            "scaling_budgets": list(SCALING_BUDGETS),
            "scaling_cases": [_case_id(b, k, m) for b, k, m in SCALING_CASES],
            "repeats": repeats,
            "timing_rounds": timing_rounds,
            "fd_pilot_paths": FD_PILOT_PATHS,
            "fd_u_curve_budget": u_budget,
            "methods": list(METHODS),
            "budget_reduction_note": (
                "Full 32-case x 40-repeat x 5-method grid uses budget 2^12 (4,096) "
                "to stay within the ~10-minute runtime cap; all 32 cases and 40 repeats "
                "are retained unchanged, supplemented by a 3-budget (2^12, 2^14, 2^16) "
                "scaling study on two representative cases and a 2^14 FD bump sweep."
            ),
        },
        "seeds": {
            "pilot_root": SEED_PILOT_ROOT,
            "accuracy_root": SEED_ACCURACY_ROOT,
            "timing_root": SEED_TIMING_ROOT,
            "scaling_root": SEED_SCALING_ROOT,
            "u_curve_root": SEED_UCURVE_ROOT,
        },
        "phase_seconds": phase_times,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"All stages complete in {phase_times['total_wall']:.1f}s -> {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run discrete barrier put Greek study.")
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "barrier-greeks-v1"),
        help="Output directory (must not exist or must be empty).",
    )
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--timing-rounds", type=int, default=TIMING_ROUNDS)
    args = parser.parse_args()
    run_study(args.output, repeats=args.repeats, timing_rounds=args.timing_rounds)


if __name__ == "__main__":
    main()
