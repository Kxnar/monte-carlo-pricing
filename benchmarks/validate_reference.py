"""Validate the native Asian put kernel against the deterministic convolution reference.

Runs all six cases of ``mcpricing.workbench.asian_cases()`` at 2^24 paths (or more)
for plain IID, antithetic, and geometric control variate estimators, compares against
``mcpricing.convolution.asian_put_reference``, and reports exact z-scores alongside
full-range inverse normal CDF error measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcpricing import native
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM
from mcpricing.workbench import asian_cases


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_inv_norm_cdf_error() -> dict:
    """Measure max absolute and relative error of inv_norm_cdf across (0, 1)."""
    central = np.linspace(1e-4, 1.0 - 1e-4, 20001)
    left_tail = np.geomspace(1e-300, 0.08, 2000)
    right_tail = 1.0 - np.geomspace(1e-16, 0.08, 2000)
    philox_edges = np.array([
        2.0**-53, 3.0 * 2.0**-53, 0.075 - 1e-12, 0.075, 0.075 + 1e-12,
        0.5, 0.925 - 1e-12, 0.925, 0.925 + 1e-12,
        1.0 - 3.0 * 2.0**-53, 1.0 - 2.0**-53,
        math.exp(-25.0) * 0.999999, math.exp(-25.0), math.exp(-25.0) * 1.000001,
    ])
    probs = np.unique(np.concatenate([left_tail, central, right_tail, philox_edges]))
    philox_mask = (probs >= 2.0**-53) & (probs <= 1.0 - 2.0**-53)

    nd = statistics.NormalDist()
    ref_stdlib = np.array([nd.inv_cdf(float(p)) for p in probs], dtype=np.float64)
    try:
        from scipy.special import ndtri
        ref_scipy = ndtri(probs)
    except ImportError:
        ref_scipy = None

    info = native.backend_info()
    backends = ["scalar"]
    if info["avx2_compiled"] and info["cpu_avx2_fma"]:
        backends.append("avx2")

    out: dict[str, dict] = {"n_points": int(len(probs)), "backends": {}}
    for be in backends:
        got = native._ext.inv_norm_cdf(probs, backend=be)
        entry: dict[str, float] = {}
        for label, ref in (("stdlib", ref_stdlib), ("scipy_ndtri", ref_scipy)):
            if ref is None:
                continue
            abs_err = np.abs(got - ref)
            rel_err = abs_err / np.maximum(np.abs(ref), 1.0)
            entry[f"max_abs_err_{label}_full"] = float(np.max(abs_err))
            entry[f"max_rel_err_{label}_full"] = float(np.max(rel_err))
            entry[f"max_abs_err_{label}_philox_range"] = float(np.max(abs_err[philox_mask]))
            entry[f"max_rel_err_{label}_philox_range"] = float(np.max(rel_err[philox_mask]))
        out["backends"][be] = entry
    return out


def validate_cases(
    *,
    n_paths: int = 1 << 24,
    pilot_paths: int = 1 << 16,
    threads: int = 2,
    base_seed: int = 20260401,
) -> dict:
    if not native.available():
        raise RuntimeError("mcpricing._native is not built.")

    cases = asian_cases()
    results = []
    for idx, case in enumerate(cases):
        times = tuple(day / 365.0 for day in case["fixing_days"])
        model = GBM(**case["model"])
        contract = AsianPut(case["strike"], times, times[-1])

        ref = asian_put_reference(model, contract)
        pilot_seed = base_seed + 100 * idx + 1
        prod_seed = base_seed + 100 * idx + 2

        fit = native.fit_control(model, contract, pilot_paths=pilot_paths, seed=pilot_seed, threads=threads)

        method_rows = {}
        for method in ("iid", "antithetic", "geometric_cv"):
            ctrl = fit if method == "geometric_cv" else None
            est = native.price_asian(
                model, contract, n_paths=n_paths, seed=prod_seed, method=method, control=ctrl, threads=threads
            )
            diff = est.price - ref.price
            z_score = diff / est.standard_error if est.standard_error > 0 else float("nan")
            method_rows[method] = {
                "price": est.price,
                "standard_error": est.standard_error,
                "error": diff,
                "z_score": z_score,
                "independent_samples": est.independent_samples,
                "path_evaluations": est.path_evaluations,
                "fixing_evaluations": est.fixing_evaluations,
                "coefficient": est.coefficient,
            }

        results.append({
            "case_id": case["case_id"],
            "n_fixings": len(times),
            "model": case["model"],
            "strike": case["strike"],
            "pilot_seed": pilot_seed,
            "prod_seed": prod_seed,
            "pilot_paths": pilot_paths,
            "control_coefficient": fit.coefficient,
            "reference": {
                "price": ref.price,
                "refinement": ref.refinement,
                "mass_error": ref.mass_error,
                "forward_error": ref.forward_error,
                "grid_points": ref.grid_points,
            },
            "estimates": method_rows,
        })

    info = native.backend_info()
    source_files = [
        "mcpricing/native.py",
        "native/philox.hpp",
        "native/inv_norm.hpp",
        "native/kernel.hpp",
        "native/kernel_impl.hpp",
        "native/kernel_scalar.cpp",
        "native/kernel_avx2.cpp",
        "native/bindings.cpp",
    ]
    return {
        "metadata": {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command": " ".join(sys.argv),
            "platform": platform.platform(),
            "python": sys.version,
            "numpy": np.__version__,
            "backend_info": info,
            "n_paths": n_paths,
            "pilot_paths": pilot_paths,
            "threads": threads,
            "base_seed": base_seed,
            "source_hashes": {f: _sha256(REPO_ROOT / f) for f in source_files if (REPO_ROOT / f).exists()},
        },
        "inv_norm_cdf_error": measure_inv_norm_cdf_error(),
        "cases": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate native Asian kernel vs convolution reference.")
    parser.add_argument("--n-paths", type=int, default=1 << 24, help="Production paths per case (default: 2^24).")
    parser.add_argument("--pilot-paths", type=int, default=1 << 16, help="Pilot paths per case (default: 2^16).")
    parser.add_argument("--threads", type=int, default=2, help="Threads to use (default: 2).")
    parser.add_argument("--output", type=Path, required=True, help="JSON output path.")
    args = parser.parse_args(argv)

    report = validate_cases(n_paths=args.n_paths, pilot_paths=args.pilot_paths, threads=args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Native backend: {report['metadata']['backend_info']['active']} | n_paths={args.n_paths:,}")
    print("\nInverse normal CDF max errors:")
    for be, errs in report["inv_norm_cdf_error"]["backends"].items():
        print(f"  {be}: {errs}")

    print(f"\n{'Case':<13} {'Fix':>3} {'Ref Price':>13} {'RefRefin':>9} | {'IID z':>8} {'IID SE':>9} | {'Anti z':>8} {'Anti SE':>9} | {'CV z':>8} {'CV SE':>9}")
    for row in report["cases"]:
        ref = row["reference"]
        iid = row["estimates"]["iid"]
        ant = row["estimates"]["antithetic"]
        cv = row["estimates"]["geometric_cv"]
        print(
            f"{row['case_id']:<13} {row['n_fixings']:>3} {ref['price']:>13.9f} {ref['refinement']:>9.2e} | "
            f"{iid['z_score']:>+8.3f} {iid['standard_error']:>9.2e} | "
            f"{ant['z_score']:>+8.3f} {ant['standard_error']:>9.2e} | "
            f"{cv['z_score']:>+8.3f} {cv['standard_error']:>9.2e}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
