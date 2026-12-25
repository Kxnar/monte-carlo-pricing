"""Reproducible benchmark comparing native C++17 kernel against NumPy baselines."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcpricing import native
from mcpricing.asian import (
    AsianEstimate,
    ControlFit,
    contract_signature,
    fit_control as ref_fit_control,
    geometric_put,
    model_signature,
    price_asian as ref_price_asian,
)
from mcpricing.gbm import AsianPut, GBM


LOCK_PATH = Path.home() / ".cache" / "mcpricing" / "bench.lock"
STALE_LOCK_SECONDS = 30 * 60


@contextmanager
def bench_lock(lock_path: Path = LOCK_PATH, poll_seconds: float = 1.0):
    """Atomically acquire the shared benchmark lock directory and always release it."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    while not acquired:
        try:
            os.mkdir(lock_path)
            acquired = True
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age > STALE_LOCK_SECONDS:
                raise RuntimeError(
                    f"Benchmark lock {lock_path} is older than {STALE_LOCK_SECONDS}s "
                    "(verify no other benchmark is running before clearing it)."
                )
            time.sleep(poll_seconds)
    try:
        yield lock_path
    finally:
        try:
            os.rmdir(lock_path)
        except OSError:
            pass


def price_asian_numpy_price_only(
    model: GBM,
    contract: AsianPut,
    *,
    n_paths: int,
    seed: int,
    method: str = "iid",
    control: ControlFit | None = None,
    block_size: int = 8192,
) -> AsianEstimate:
    """Fair price-only NumPy baseline: no vega terms, L2-friendly blocks, in-place ops."""
    times = np.asarray(contract.fixing_times, dtype=np.float64)
    m = len(times)
    dt = np.empty(m, dtype=np.float64)
    dt[0] = times[0]
    if m > 1:
        dt[1:] = np.diff(times)
    drift = model.rate - model.dividend - 0.5 * model.volatility * model.volatility
    drift_dt = drift * dt
    vol_sqrt_dt = model.volatility * np.sqrt(dt)
    disc = math.exp(-model.rate * contract.maturity)
    inv_m = 1.0 / m
    strike_scaled = contract.strike * m / model.spot
    disc_spot_inv_m = disc * model.spot * inv_m

    coefficient = None
    known = 0.0
    if method == "geometric_cv":
        if not isinstance(control, ControlFit):
            raise ValueError("Geometric CV requires a ControlFit.")
        coefficient = float(control.coefficient)
        known = float(geometric_put(model, contract))

    independent = n_paths // 2 if method == "antithetic" else n_paths
    bs = min(block_size, independent)
    rng = np.random.default_rng(seed)

    # Preallocate reusable L2-resident 1D work buffers.
    z_buf = np.empty(bs, dtype=np.float64)
    tmp_buf = np.empty(bs, dtype=np.float64)
    log_a_buf = np.empty(bs, dtype=np.float64)
    arith_a_buf = np.empty(bs, dtype=np.float64)
    if method == "antithetic":
        log_b_buf = np.empty(bs, dtype=np.float64)
        arith_b_buf = np.empty(bs, dtype=np.float64)
    elif method == "geometric_cv":
        log_sum_buf = np.empty(bs, dtype=np.float64)

    total_n = 0
    total_mean = 0.0
    total_m2 = 0.0

    for start in range(0, independent, bs):
        n = min(bs, independent - start)
        z = z_buf[:n]
        tmp = tmp_buf[:n]
        log_a = log_a_buf[:n]
        arith_a = arith_a_buf[:n]
        log_a.fill(0.0)
        arith_a.fill(0.0)

        if method == "iid":
            for j in range(m):
                rng.standard_normal(out=z)
                np.multiply(z, vol_sqrt_dt[j], out=tmp)
                tmp += drift_dt[j]
                log_a += tmp
                np.exp(log_a, out=tmp)
                arith_a += tmp
            np.subtract(strike_scaled, arith_a, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            tmp *= disc_spot_inv_m
            vals = tmp
        elif method == "antithetic":
            log_b = log_b_buf[:n]
            arith_b = arith_b_buf[:n]
            log_b.fill(0.0)
            arith_b.fill(0.0)
            for j in range(m):
                rng.standard_normal(out=z)
                np.multiply(z, vol_sqrt_dt[j], out=tmp)
                log_a += drift_dt[j]
                log_a += tmp
                log_b += drift_dt[j]
                log_b -= tmp
                np.exp(log_a, out=tmp)
                arith_a += tmp
                np.exp(log_b, out=tmp)
                arith_b += tmp
            np.subtract(strike_scaled, arith_a, out=arith_a)
            np.maximum(arith_a, 0.0, out=arith_a)
            np.subtract(strike_scaled, arith_b, out=arith_b)
            np.maximum(arith_b, 0.0, out=arith_b)
            arith_a += arith_b
            arith_a *= 0.5 * disc_spot_inv_m
            vals = arith_a
        else:
            log_sum = log_sum_buf[:n]
            log_sum.fill(0.0)
            for j in range(m):
                rng.standard_normal(out=z)
                np.multiply(z, vol_sqrt_dt[j], out=tmp)
                tmp += drift_dt[j]
                log_a += tmp
                log_sum += log_a
                np.exp(log_a, out=tmp)
                arith_a += tmp
            np.subtract(strike_scaled, arith_a, out=arith_a)
            np.maximum(arith_a, 0.0, out=arith_a)
            arith_a *= disc_spot_inv_m
            log_sum *= inv_m
            np.exp(log_sum, out=tmp)
            tmp *= model.spot
            np.subtract(contract.strike, tmp, out=tmp)
            np.maximum(tmp, 0.0, out=tmp)
            tmp *= disc
            tmp -= known
            tmp *= coefficient
            arith_a -= tmp
            vals = arith_a

        mean = float(vals.mean())
        vals -= mean
        m2 = float(np.dot(vals, vals))
        if total_n == 0:
            total_n = n
            total_mean = mean
            total_m2 = m2
        else:
            delta = mean - total_mean
            new_n = total_n + n
            total_m2 += m2 + delta * delta * (total_n * n / new_n)
            total_mean += delta * (n / new_n)
            total_n = new_n

    se = math.sqrt(max(total_m2 / (total_n - 1), 0.0) / total_n)
    return AsianEstimate(total_mean, se, total_n, int(n_paths), int(n_paths) * m, coefficient)


def _summarize_seconds(samples_s: list[float], path_fixings: int) -> dict:
    s_sorted = sorted(samples_s)
    n = len(s_sorted)
    q1 = float(np.percentile(s_sorted, 25))
    med = float(np.percentile(s_sorted, 50))
    q3 = float(np.percentile(s_sorted, 75))
    scale_ns = 1e9 / path_fixings
    return {
        "repeats": n,
        "seconds": {"median": med, "q1": q1, "q3": q3, "min": s_sorted[0], "max": s_sorted[-1]},
        "ns_per_path_fixing": {
            "median": med * scale_ns,
            "q1": q1 * scale_ns,
            "q3": q3 * scale_ns,
        },
    }


def _interleaved_time(callables: dict[str, callable], repeats: int, warmup: int = 1) -> dict[str, list[float]]:
    names = list(callables.keys())
    for _ in range(warmup):
        for name in names:
            callables[name]()
    timings: dict[str, list[float]] = {name: [] for name in names}
    for r in range(repeats):
        order = names if (r % 2 == 0) else list(reversed(names))
        for name in order:
            t0 = time.perf_counter()
            callables[name]()
            t1 = time.perf_counter()
            timings[name].append(t1 - t0)
    return timings


def _cpu_name() -> str:
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _component_breakdown(model: GBM, contract: AsianPut, n_paths: int, repeats: int) -> dict:
    """Measure time spent in RNG, exponentials, and the rest for NumPy vs native."""
    m = len(contract.fixing_times)
    total_pf = n_paths * m
    bs = 8192
    n_blocks = n_paths // bs

    z = np.empty(bs, dtype=np.float64)
    x = np.linspace(-0.3, 0.3, bs, dtype=np.float64)
    out = np.empty(bs, dtype=np.float64)

    def np_rng_only():
        rng = np.random.default_rng(12345)
        for _ in range(n_blocks * m):
            rng.standard_normal(out=z)

    def np_exp_only():
        for _ in range(n_blocks * m):
            np.exp(x, out=out)

    def np_full_iid():
        price_asian_numpy_price_only(model, contract, n_paths=n_paths, seed=12345, method="iid", block_size=bs)

    def nat_full_iid():
        native.price_asian(model, contract, n_paths=n_paths, seed=12345, method="iid", threads=1)

    funcs = {
        "numpy_rng": np_rng_only,
        "numpy_exp": np_exp_only,
        "numpy_price_only_iid": np_full_iid,
        "native_iid": nat_full_iid,
    }
    if hasattr(native._ext, "benchmark_stages"):
        funcs["native_philox_only"] = lambda: native._ext.benchmark_stages(n_paths, m, 12345, "philox", "auto")
        funcs["native_philox_invnorm"] = lambda: native._ext.benchmark_stages(n_paths, m, 12345, "philox_invnorm", "auto")
        funcs["native_exp_only"] = lambda: native._ext.benchmark_stages(n_paths, m, 12345, "exp", "auto")

    raw = _interleaved_time(funcs, repeats=repeats, warmup=2)
    summary = {k: _summarize_seconds(v, total_pf) for k, v in raw.items()}

    np_total = summary["numpy_price_only_iid"]["ns_per_path_fixing"]["median"]
    np_rng = summary["numpy_rng"]["ns_per_path_fixing"]["median"]
    np_exp = summary["numpy_exp"]["ns_per_path_fixing"]["median"]
    summary["derived_ns_per_path_fixing"] = {
        "numpy_total": np_total,
        "numpy_rng": np_rng,
        "numpy_exp": np_exp,
        "numpy_other": max(0.0, np_total - np_rng - np_exp),
    }
    if "native_philox_invnorm" in summary and "native_exp_only" in summary:
        nat_total = summary["native_iid"]["ns_per_path_fixing"]["median"]
        nat_philox = summary["native_philox_only"]["ns_per_path_fixing"]["median"]
        nat_rng = summary["native_philox_invnorm"]["ns_per_path_fixing"]["median"]
        nat_exp = summary["native_exp_only"]["ns_per_path_fixing"]["median"]
        summary["derived_ns_per_path_fixing"].update({
            "native_total": nat_total,
            "native_philox": nat_philox,
            "native_invnorm_est": max(0.0, nat_rng - nat_philox),
            "native_rng_total": nat_rng,
            "native_exp": nat_exp,
            "native_other": max(0.0, nat_total - nat_rng - nat_exp),
            "saved_rng_ns": np_rng - nat_rng,
            "saved_exp_ns": np_exp - nat_exp,
            "saved_other_ns": (np_total - np_rng - np_exp) - max(0.0, nat_total - nat_rng - nat_exp),
        })
    return summary


def run_benchmark(
    *,
    repeats: int = 15,
    path_counts: tuple[int, ...] = (65536, 1048576),
    fixing_counts: tuple[int, ...] = (12, 52),
    methods: tuple[str, ...] = ("iid", "antithetic", "geometric_cv"),
    thread_counts: tuple[int, ...] = (1, 2, 4, 6),
    include_numpy: bool = True,
    include_ref_numpy: bool = True,
    include_breakdown: bool = True,
    backend: str = "auto",
) -> dict:
    if not native.available():
        raise RuntimeError("mcpricing._native is not built; cannot benchmark native kernel.")

    model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.2)
    info = native.backend_info()
    rows = []

    for m in fixing_counts:
        contract = AsianPut(100.0, tuple((i + 1) / m for i in range(m)), 1.0)
        fit_nat = native.fit_control(model, contract, pilot_paths=16384, seed=100 + m)
        fit_np = ref_fit_control(model, contract, pilot_paths=16384, seed=200 + m)

        for n_paths in path_counts:
            pf = n_paths * m
            for method in methods:
                ctrl_nat = fit_nat if method == "geometric_cv" else None
                ctrl_np = fit_np if method == "geometric_cv" else None
                known = float(geometric_put(model, contract)) if method == "geometric_cv" else 0.0
                coeff = float(fit_nat.coefficient) if method == "geometric_cv" else 0.0

                funcs: dict[str, callable] = {
                    "native_1t": (
                        lambda c=contract, n=n_paths, meth=method, cf=coeff, kn=known, be=backend:
                        native._ext.price_asian(
                            model.spot, model.rate, model.dividend, model.volatility,
                            c.strike, c.maturity, list(c.fixing_times),
                            n, 42, method=meth, coefficient=cf, known_geometric=kn,
                            threads=1, backend=be,
                        )
                    )
                    if backend != "auto"
                    else (
                        lambda c=contract, n=n_paths, meth=method, cn=ctrl_nat:
                        native.price_asian(model, c, n_paths=n, seed=42, method=meth, control=cn, threads=1)
                    )
                }
                if include_numpy:
                    funcs["numpy_price_only"] = (
                        lambda c=contract, n=n_paths, meth=method, cn=ctrl_np:
                        price_asian_numpy_price_only(model, c, n_paths=n, seed=42, method=meth, control=cn)
                    )
                if include_ref_numpy:
                    funcs["numpy_ref"] = (
                        lambda c=contract, n=n_paths, meth=method, cn=ctrl_np:
                        ref_price_asian(model, c, n_paths=n, seed=42, method=meth, control=cn)
                    )

                raw = _interleaved_time(funcs, repeats=repeats, warmup=1)
                row = {
                    "fixings": m,
                    "n_paths": n_paths,
                    "path_fixings": pf,
                    "method": method,
                    "results": {k: _summarize_seconds(v, pf) for k, v in raw.items()},
                }
                nat_med = row["results"]["native_1t"]["seconds"]["median"]
                if "numpy_price_only" in row["results"]:
                    row["speedup_vs_price_only_numpy"] = row["results"]["numpy_price_only"]["seconds"]["median"] / nat_med
                if "numpy_ref" in row["results"]:
                    row["speedup_vs_ref_numpy"] = row["results"]["numpy_ref"]["seconds"]["median"] / nat_med
                rows.append(row)

    # Thread scaling on 1,048,576 paths (or largest path count), 52 fixings (or largest), geometric_cv & iid.
    scale_m = max(fixing_counts)
    scale_n = max(path_counts)
    scale_contract = AsianPut(100.0, tuple((i + 1) / scale_m for i in range(scale_m)), 1.0)
    scale_fit = native.fit_control(model, scale_contract, pilot_paths=16384, seed=999)
    scale_pf = scale_n * scale_m

    thread_scaling = []
    for method in methods:
        ctrl = scale_fit if method == "geometric_cv" else None
        t_funcs = {
            f"t{t}": (
                lambda t_val=t, meth=method, c_obj=ctrl:
                native.price_asian(model, scale_contract, n_paths=scale_n, seed=42, method=meth, control=c_obj, threads=t_val)
            )
            for t in thread_counts
        }
        raw_t = _interleaved_time(t_funcs, repeats=repeats, warmup=1)
        res_t = {k: _summarize_seconds(v, scale_pf) for k, v in raw_t.items()}
        base_s = res_t[f"t{thread_counts[0]}"]["seconds"]["median"]
        thread_scaling.append({
            "fixings": scale_m,
            "n_paths": scale_n,
            "path_fixings": scale_pf,
            "method": method,
            "threads": list(thread_counts),
            "results": res_t,
            "scaling_vs_1t": {
                f"t{t}": base_s / res_t[f"t{t}"]["seconds"]["median"] for t in thread_counts
            },
        })

    breakdown = None
    if include_breakdown:
        b_contract = AsianPut(100.0, tuple((i + 1) / 52.0 for i in range(52)), 1.0)
        breakdown = _component_breakdown(model, b_contract, n_paths=262144, repeats=repeats)

    compiler_flags = (
        {"base": ["/O2", "/std:c++17", "/EHsc"], "avx2_tu": ["/arch:AVX2"]}
        if sys.platform == "win32"
        else {"base": ["-O3", "-std=c++17"], "avx2_tu": ["-mavx2", "-mfma"]}
    )

    return {
        "metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cpu": _cpu_name(),
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "compiler": info["compiler"],
            "compiler_flags": compiler_flags,
            "backend_info": info,
            "requested_backend": backend,
            "repeats": repeats,
        },
        "single_thread_matrix": rows,
        "thread_scaling": thread_scaling,
        "component_breakdown_52f_262144p": breakdown,
    }


def _print_summary(report: dict) -> None:
    meta = report["metadata"]
    print(f"CPU: {meta['cpu']} | Compiler: {meta['compiler']} | Active ISA: {meta['backend_info']['active']}")
    print(f"Python: {meta['python'].splitlines()[0]} | NumPy: {meta['numpy']} | Repeats: {meta['repeats']}")
    print()
    print(f"{'Fix':>3} {'Paths':>9} {'Method':<13} {'Native(ns/pf)':>14} {'PriceOnlyNP':>13} {'RefNP':>10} {'vsPriceNP':>10} {'vsRefNP':>9}")
    for row in report["single_thread_matrix"]:
        nat = row["results"]["native_1t"]["ns_per_path_fixing"]
        po = row["results"].get("numpy_price_only", {}).get("ns_per_path_fixing", {}).get("median", float("nan"))
        rf = row["results"].get("numpy_ref", {}).get("ns_per_path_fixing", {}).get("median", float("nan"))
        sp_po = row.get("speedup_vs_price_only_numpy", float("nan"))
        sp_rf = row.get("speedup_vs_ref_numpy", float("nan"))
        print(
            f"{row['fixings']:>3} {row['n_paths']:>9} {row['method']:<13} "
            f"{nat['median']:>7.2f} [{nat['q1']:.2f}-{nat['q3']:.2f}] "
            f"{po:>10.2f} "
            f"{rf:>10.2f} "
            f"{sp_po:>9.2f}x {sp_rf:>8.2f}x"
        )
    print()
    print("Thread scaling:")
    for row in report["thread_scaling"]:
        parts = [
            f"{t}T: {row['results'][f't{t}']['ns_per_path_fixing']['median']:.2f} ns/pf "
            f"({row['scaling_vs_1t'][f't{t}']:.2f}x)"
            for t in row["threads"]
        ]
        print(f"  {row['fixings']}f {row['n_paths']}p {row['method']:<12} | " + " | ".join(parts))

    if report.get("component_breakdown_52f_262144p"):
        d = report["component_breakdown_52f_262144p"]["derived_ns_per_path_fixing"]
        print()
        print("Component breakdown (52 fixings, 262,144 paths, ns/path-fixing):")
        print(f"  NumPy price-only: total={d['numpy_total']:.2f}, rng={d['numpy_rng']:.2f}, exp={d['numpy_exp']:.2f}, other={d['numpy_other']:.2f}")
        if "native_total" in d:
            print(
                f"  Native (1T):      total={d['native_total']:.2f}, philox={d['native_philox']:.2f}, "
                f"invnorm~={d['native_invnorm_est']:.2f}, exp={d['native_exp']:.2f}, other={d['native_other']:.2f}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark mcpricing native kernel vs NumPy baselines.")
    parser.add_argument("--output", type=Path, required=True, help="Path to write JSON benchmark output.")
    parser.add_argument("--repeats", type=int, default=15, help="Interleaved repeats per case (default: 15).")
    parser.add_argument("--quick", action="store_true", help="Short run for iterative optimization checks.")
    parser.add_argument("--native-only", action="store_true", help="Skip NumPy baselines (for fast kernel iteration).")
    parser.add_argument("--backend", choices=("auto", "scalar", "avx2"), default="auto")
    args = parser.parse_args(argv)

    if args.quick:
        kwargs = dict(
            repeats=max(args.repeats, 7),
            path_counts=(65536,),
            fixing_counts=(12, 52),
            methods=("iid", "antithetic", "geometric_cv"),
            thread_counts=(1, 4),
            include_numpy=not args.native_only,
            include_ref_numpy=False,
            include_breakdown=not args.native_only,
            backend=args.backend,
        )
    else:
        kwargs = dict(
            repeats=args.repeats,
            path_counts=(65536, 1048576),
            fixing_counts=(12, 52),
            methods=("iid", "antithetic", "geometric_cv"),
            thread_counts=(1, 2, 4, 6),
            include_numpy=not args.native_only,
            include_ref_numpy=not args.native_only,
            include_breakdown=not args.native_only,
            backend=args.backend,
        )

    with bench_lock():
        report = run_benchmark(**kwargs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
