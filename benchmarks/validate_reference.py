"""Compare the compiled Asian kernel with deterministic prices, and its inverse normal with SciPy.

    python -m benchmarks.validate_reference --output DIR [--threads 2]

The six cases of workbench.asian_cases() are priced with 2^24 paths and four seeds, by plain Monte Carlo,
antithetic pairs and the geometric control (coefficient from the pilot stream), and with 2^20 paths by the
known part plus the compiled smoothed remainder. Errors are taken against convolution.asian_put_reference.
If the kernel is right, error / standard error is a standard normal number. With one fixing the control and
the split leave no variance; those cells are left out of the z-scores and their absolute error is recorded.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from benchmarks.kernel_bench import HASHES
from benchmarks.rqmc_study import save, source_hashes
from mcpricing import native
from mcpricing.asian import _Moments
from mcpricing.conditioning import gbm_known_part
from mcpricing.convolution import asian_put_reference
from mcpricing.workbench import _decode_asian, asian_cases

PATHS, SMOOTH_PATHS, PILOT_PATHS, SEEDS = 1 << 24, 1 << 20, 1 << 16, (1, 2, 3, 4)
BASE_SEED = 20261226


def smoothed_price(model, contract, seed, threads):
    gaps = np.diff(contract.fixing_times, prepend=0.)[:, None]
    shape, moments = (len(gaps), 8192), _Moments()
    means = np.broadcast_to((model.rate-model.dividend-.5*model.volatility**2)*gaps, shape)
    sds = np.broadcast_to(model.volatility*np.sqrt(gaps), shape)
    for start in range(0, SMOOTH_PATHS, 8192):
        normals = np.concatenate([native._ext.normals(seed, start+i, 512, len(gaps)) for i in range(0, 8192, 512)])
        moments.update(native.smoothed_remainder(model.spot, contract.strike, means, sds, normals.T, threads=threads))
    discount = math.exp(-model.rate*contract.maturity)
    return (gbm_known_part(model, contract)+discount*moments.mean[0],
            discount*math.sqrt(moments.covariance[0, 0]/moments.n))


def run(threads):
    rows = []
    for index, case in enumerate(asian_cases()):
        model, contract = _decode_asian(case)
        reference = asian_put_reference(model, contract)
        for replicate in SEEDS:
            seed = BASE_SEED+1000*index+10*replicate
            fit = native.fit_control(model, contract, pilot_paths=PILOT_PATHS, seed=seed+1, threads=threads)
            estimates = {}
            for method in ("iid", "antithetic", "geometric_cv"):
                result = native.price_asian(model, contract, n_paths=PATHS, seed=seed, method=method, threads=threads,
                                            control=fit if method == "geometric_cv" else None)
                estimates[method] = result.price, result.standard_error
            if len(contract.fixing_times) > 1:
                estimates["smoothed"] = smoothed_price(model, contract, seed+2, threads)
            for method, (price, error) in estimates.items():
                degenerate = len(contract.fixing_times) == 1 and method == "geometric_cv"
                rows.append({"case": case["case_id"], "seed": seed, "method": method, "price": price,
                             "standard_error": error, "reference": reference.price,
                             "reference_refinement": reference.refinement, "error": price-reference.price,
                             "z": None if degenerate else (price-reference.price)/error})
            print(case["case_id"], replicate, *(f"{r['method']} {r['error']:+.2e} z={r['z'] or 0:+.2f}"
                                                for r in rows[-len(estimates):]), flush=True)
    z = np.array([r["z"] for r in rows if r["z"] is not None])
    summary = {"count": len(z), "mean": z.mean(), "mean_square": float(np.mean(z**2)), "largest": float(np.abs(z).max()),
               "above_1.96": int(np.sum(np.abs(z) > 1.96))}
    print(summary)
    return {"paths": PATHS, "smooth_paths": SMOOTH_PATHS, "pilot_paths": PILOT_PATHS, "z_scores": summary,
            "estimates": rows, "inverse_normal": inverse_normal_errors(), "kernel": native.backend_info()}


def inverse_normal_errors():
    """Largest errors against scipy.special.ndtri, relative to max(1, |z|)."""
    from scipy.special import ndtri
    u = np.unique(np.concatenate((np.geomspace(1e-300, .08, 4000), np.linspace(1e-4, 1-1e-4, 20001),
                                  1-np.geomspace(1e-16, .08, 4000), [.075, .925, 2.**-53, 1-2.**-53])))
    exact = ndtri(u)
    return {backend: float(np.max(np.abs(native._ext.inv_norm_cdf(u, backend=backend)-exact)/np.maximum(1, np.abs(exact))))
            for backend in ("scalar", native.backend_info()["active"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output, "validation", lambda: run(args.threads),
         {**HASHES, **source_hashes(["benchmarks/validate_reference.py", "mcpricing/convolution.py",
                                     "mcpricing/conditioning.py"])})


if __name__ == "__main__":
    main()
