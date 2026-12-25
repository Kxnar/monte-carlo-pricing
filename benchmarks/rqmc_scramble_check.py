"""Hash scrambling against true nested uniform (Owen) scrambling.

    python -m benchmarks.rqmc_scramble_check [--parts ...]   # scramble-<part>.json

mcpricing.qmc derives every digit flip from one 32-bit seed per dimension. Owen's variance
theorems assume an independent random flip for each digit prefix. Both give unbiased estimates;
this measures whether they also have the same RMSE.

First check, exact answer known: for f(u) = u in one dimension, nested uniform scrambling of
n = 2^m Sobol' points puts one independent uniform point in each interval of length 1/n, so the
variance of the mean is 1 / (12 n^3). Second check: the Asian put, both scramblings side by side.
Third: for the one-fixing put, how much of the exact nested variance comes from the cell u < 1/n.
"""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.rqmc_study import CASES, REPOSITORY, ROOT_SEED, case_header, error_summary, payoff_means, save
from mcpricing.gbm import summary_from_brownian
from mcpricing.qmc import brownian_matrix, norm_ppf, sobol_points, sobol_uint32
from mcpricing.workbench import _decode_asian, file_hash

LINEAR_N, LINEAR_REPLICATES = (4, 16, 64, 256, 1024, 4096), 10_000
ASIAN_N = {"monthly-K100": (64, 256, 1024), "stress-52": (64, 256), "one-fixing": (64, 1024, 4096)}
ASIAN_CONSTRUCTIONS = ("increments", "pca")
ASIAN_REPLICATES = 4000
CELL_N = (64, 1024, 4096, 65536)


def nested_uniform(n, dimension, rng):
    """True Owen scrambling of the first n = 2^m Sobol' points.

    Digit k + 1 is flipped by an independent bit attached to the k digits before it. Every
    coordinate takes each m-digit value once, so all later digits belong to different prefixes
    and are independent uniforms.
    """
    m = n.bit_length() - 1
    top = (sobol_uint32(n, dimension) >> np.uint32(32 - m)).astype(np.int64)
    columns = np.arange(dimension)
    scrambled = np.zeros_like(top)
    for k in range(m):
        flips = rng.integers(0, 2, (1 << k, dimension))
        digit = (top >> (m - 1 - k)) & 1
        scrambled |= (digit ^ flips[top >> (m - k), columns]) << (m - 1 - k)
    return np.clip((scrambled + rng.random(top.shape)) / n, 2.0**-53, 1 - 2.0**-53)


def run_linear(rng):
    rows = []
    for n in LINEAR_N:
        for name, draw in (("hash", lambda: sobol_points(n, 1, seed=rng)),
                           ("nested", lambda: nested_uniform(n, 1, rng))):
            means = np.array([draw().mean() for _ in range(LINEAR_REPLICATES)])
            scaled = (means - 0.5) ** 2 * 12 * n**3
            rows.append({"n": n, "scramble": name, "variance_over_theory": scaled.mean(),
                         "standard_error": scaled.std() / np.sqrt(LINEAR_REPLICATES)})
    return {"replicates": LINEAR_REPLICATES, "cells": rows}


def run_cells():
    """One fixing, no simulation: the variance of the nested mean is sum_i Var(f | cell i) / n^2.

    Each cell [i/n, (i+1)/n) is integrated by Gauss-Legendre after u = i/n + s^4 / n, which
    smooths the unbounded slope of the normal quantile at 0.
    """
    model, contract = _decode_asian(CASES["one-fixing"])
    nodes, weights = np.polynomial.legendre.leggauss(40)
    s = (nodes + 1) / 2
    w = weights / 2 * 4 * s**3
    rows = []
    for n in CELL_N:
        u = (np.arange(n)[:, None] + s**4) / n
        W = np.sqrt(contract.maturity) * norm_ppf(u).reshape(-1, 1)
        payoff = contract.payoff(model, summary_from_brownian(model, contract.fixing_times, W).arithmetic)
        payoff = payoff.reshape(n, -1)
        variance = ((payoff - (payoff @ w)[:, None]) ** 2) @ w
        rows.append({"n": n, "nested_sd": np.sqrt(variance.sum()) / n,
                     "first_cell_share": variance[0] / variance.sum()})
    return {"cells": rows}


def run_asian(case_id, rng):
    model, contract, _, header = case_header(case_id)
    times = contract.fixing_times
    # With one fixing the control is the payoff itself and there is no error left to compare.
    controls = {"none": 0.0} if len(times) == 1 else {"none": 0.0, "unit": 1.0}
    rows = []
    for construction in ASIAN_CONSTRUCTIONS:
        A = brownian_matrix(times, construction)
        for n in ASIAN_N[case_id]:
            nested = np.empty((ASIAN_REPLICATES, 2))
            for r in range(ASIAN_REPLICATES):
                paths = summary_from_brownian(model, times, norm_ppf(nested_uniform(n, len(times), rng)) @ A.T)
                nested[r] = (contract.payoff(model, paths.arithmetic).mean(),
                             contract.payoff(model, paths.geometric).mean())
            hashed = payoff_means(construction, model, contract, n, ASIAN_REPLICATES, int(rng.integers(2**63)))
            for control, beta in controls.items():
                h, e = (error_summary(means[:, 0] - header["reference"]
                                      - beta * (means[:, 1] - header["geometric_mean"]))
                        for means in (hashed, nested))
                ratio = h["rmse"] / e["rmse"]
                rows.append({"construction": construction, "n": n, "control": control,
                             "hash_rmse": h["rmse"], "nested_rmse": e["rmse"], "ratio": ratio,
                             "ratio_standard_error": ratio * np.hypot(h["rmse_relative_se"],
                                                                      e["rmse_relative_se"])})
    return {"replicates": ASIAN_REPLICATES, "cells": rows}


if __name__ == "__main__":
    parts = ["linear", *ASIAN_N, "cells"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parts", nargs="+", choices=parts, default=parts)
    parser.add_argument("--output", type=Path, default=REPOSITORY / "results" / "rqmc-v1")
    args = parser.parse_args()
    for part in args.parts:
        rng = np.random.default_rng(np.random.SeedSequence(ROOT_SEED, spawn_key=(4, parts.index(part))))
        save(args.output, f"scramble-{part}", lambda: {
            "script_sha256": file_hash(Path(__file__)),
            **(run_linear(rng) if part == "linear" else run_cells() if part == "cells"
               else run_asian(part, rng))})
