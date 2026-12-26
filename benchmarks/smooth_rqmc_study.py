"""Does quasi-Monte Carlo gain on top of the split and smoothed arithmetic Asian put?

    python -m benchmarks.smooth_rqmc_study PART [--cases ...] [--output DIR]

Parts, one output file per part and case, finished files are skipped:

    pilot      coordinate orders and tail widths, on pilot seeds; mcpricing.smooth_qmc is then frozen
    accuracy   plain put, geometric control, split, smooth, smooth + wide tails; MC and RQMC, equal n
    bias       time-stepping bias of the Heston remainder at 1, 2 and 4 steps per month
    coverage   Student-t intervals from 8, 16 and 32 randomisations at small n

One observation is the mean of n paths: one scrambled point set, or n independent paths. All
errors are discounted and taken against convolution.asian_put_reference (GBM) or the recorded
deterministic prices of results/heston-reference-v1 (Heston cases A, B, C).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.special import chndtrix, ndtr

from benchmarks.heston_reference import CASES as HESTON_CASES
from benchmarks.rqmc_study import (CASES as ASIAN_CASES, COVERAGE_BATCH_SIZES, REPOSITORY, error_summary,
                                   interval_counts, save, source_hashes)
from mcpricing.asian import geometric_put
from mcpricing.conditioning import gbm_known_part, heston_known_part, remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut
from mcpricing.heston import heston_geometric_put
from mcpricing.heston_paths import _trapezoid, return_moments
from mcpricing.qmc import CONSTRUCTIONS, brownian_matrix, randomised_means
from mcpricing.smooth_qmc import SCALE, WIDENED, gbm_remainder, heston_remainder, reflect
from mcpricing.workbench import _decode_asian

ROOT_SEED = 20261230
HASHES = source_hashes((
    "benchmarks/smooth_rqmc_study.py", "benchmarks/rqmc_study.py", "mcpricing/smooth_qmc.py", "mcpricing/qmc.py",
    "mcpricing/conditioning.py", "mcpricing/heston_paths.py", "mcpricing/heston.py", "mcpricing/convolution.py",
    "mcpricing/asian.py", "mcpricing/gbm.py", "mcpricing/data/joe_kuo_260.txt"))
GBM_CASES = tuple(name for name in ASIAN_CASES if name != "one-fixing")
HESTON = ("A", "B", "C")
BLOCK = 4096

PILOT_N, PILOT_R = 1024, 128
ORDERS = ("variance first", "returns first", "interleaved")
WIDTHS = ((0, 1.0), (1, 1.3), (2, 1.15), (2, 1.3), (2, 1.5), (4, 1.3))
CONTROL_PILOT = 2**16

ACCURACY_N = tuple(2**k for k in range(6, 15))
ACCURACY_R = 32
WIDE = {"smooth": (0, 1.0), "smooth-wide": (WIDENED, SCALE)}

BIAS_STEPS, BIAS_N, BIAS_R = (4, 2, 1), 2**13, 32
BIAS_SCHEMES = ("qe", "euler", "exact")

COVERAGE_CASES = ("monthly-K100", *HESTON)
COVERAGE_STRIKES = (80.0, 100.0)
COVERAGE_N, COVERAGE_R = (64, 256), 32_000


def seed_for(*keys):
    """Distinct streams for distinct cells; every key is a position in a fixed list or an integer."""
    return np.random.SeedSequence(ROOT_SEED, spawn_key=tuple(int(k) for k in keys))


PART_KEY = {"pilot": 0, "accuracy": 1, "bias": 2, "coverage": 3, "control": 4}


class Problem:
    """A model, its strikes and everything known exactly about them."""

    def __init__(self, case, strikes=None):
        self.case, self.heston = case, case in HESTON
        self.index = (*GBM_CASES, *HESTON).index(case)
        if self.heston:
            self.model, self.times, every = HESTON_CASES[case][:3]
            record = json.loads((REPOSITORY / f"results/heston-reference-v1/case-{case}.json").read_text(encoding="utf-8"))
            recorded = dict(zip(record["strikes"], record["prices"]))
        else:
            self.model, contract = _decode_asian(ASIAN_CASES[case])
            self.times, every = contract.fixing_times, (contract.strike,)
        self.strikes = tuple(k for k in every if strikes is None or k in strikes)
        self.contracts = [AsianPut(k, self.times, self.times[-1]) for k in self.strikes]
        self.discount = math.exp(-self.model.rate * self.times[-1])
        known, geometric = ((heston_known_part, lambda m, c: heston_geometric_put(m, c).price) if self.heston
                            else (gbm_known_part, geometric_put))
        self.known = [known(self.model, c) for c in self.contracts]
        self.geometric = [geometric(self.model, c) for c in self.contracts]
        self.reference = [recorded[k] if self.heston else asian_put_reference(self.model, c).price
                          for k, c in zip(self.strikes, self.contracts)]

    def smooth(self, construction="pca", widened=WIDENED, scale=SCALE, **heston):
        """(dimension, function) of the smoothed remainder, one array per strike."""
        if self.heston:
            return heston_remainder(self.model, self.times, self.strikes, widened=widened, scale=scale, **heston)
        return gbm_remainder(self.model, self.times, self.strikes, construction, widened, scale)

    def full(self, construction="pca"):
        """(dimension, function) of A and G for the methods that simulate log G as well.

        GBM: the usual path construction. Heston: the first coordinate moves log G, then the
        coordinates of the smoothed remainder in their frozen order.
        """
        m = len(self.times)
        gaps = np.diff(self.times, prepend=0.0)
        if not self.heston:
            s = self.model.volatility
            matrix = s * brownian_matrix(self.times, construction).T
            drift = (self.model.rate - self.model.dividend - 0.5 * s * s) * np.array(self.times)

            def averages(z):
                logs = drift + z @ matrix
                return self.model.spot * np.exp(logs).mean(axis=1), self.model.spot * np.exp(logs.mean(axis=1))
            return m, averages
        P = np.diff(brownian_matrix(self.times, "pca"), axis=0, prepend=0.0) / np.sqrt(gaps)[:, None]
        weights = np.arange(m, 0, -1)[:, None]

        def averages(z):
            variance, y = z[:, 1::2].T, z[:, 2::2].T
            pairs = return_moments(self.model, self.times, (1,), len(z), None, "qe", (P @ variance)[:, None])
            means, sds = (np.array(x)[:, 0] for x in zip(*pairs))
            u = weights * sds
            length = np.sqrt(np.sum(u**2, axis=0))
            u = u / np.where(length > 0, length, 1)
            logs = np.cumsum(means + sds * (u * z[:, 0] + reflect(u, y)), axis=0)
            return self.model.spot * np.exp(logs).mean(axis=0), self.model.spot * np.exp(logs.mean(axis=0))
        return 2 * m, averages

    def put(self, strike, average):
        return self.discount * np.maximum(strike - average, 0)

    def control_coefficients(self):
        """Path-level regression coefficient of the geometric put, from its own pilot stream."""
        dimension, averages = self.full()
        rng = np.random.default_rng(seed_for(PART_KEY["control"], self.index))
        a, g = np.hstack([averages(rng.standard_normal((BLOCK, dimension))) for _ in range(CONTROL_PILOT // BLOCK)])
        out = []
        for k in self.strikes:
            c = np.cov(self.put(k, a), self.put(k, g))
            out.append(c[0, 1] / c[1, 1])
        return out

    def full_errors(self, construction, betas):
        """Errors of the plain put, the control and the split, strike by strike."""
        dimension, averages = self.full(construction)

        def integrand(z):
            a, g = averages(z)
            out = []
            for k, beta, known, geometric, exact in zip(self.strikes, betas, self.known, self.geometric, self.reference):
                plain = self.put(k, a) - exact
                out += [plain, plain - beta * (self.put(k, g) - geometric),
                        known - exact + self.discount * remainder(k, a, g)]
            return out
        return dimension, integrand


def observations(source, dimension, integrand, n, count, seed):
    """Means of n paths, shape (functions, count): independent paths or scrambled Sobol' points."""
    if source != "mc":
        return randomised_means(integrand, dimension, n, count, seed, BLOCK)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(count):
        total = 0.0
        for start in range(0, n, BLOCK):
            values = integrand(rng.standard_normal((min(BLOCK, n - start), dimension)))
            total = total + np.array([v.sum() for v in values])
        means.append(total / n)
    return np.array(means).T


class ExactTransition:
    """The exact variance law as a smooth increasing function of a normal, tabulated once per step.

    sqrt(v_new) is splined over (sqrt(v), z); v beyond the table and |z| > 6.5 are clipped.
    """

    def __init__(self, model, times, steps):
        gaps = np.diff(times, prepend=0.0)
        if np.ptp(gaps) > 1e-12:
            raise ValueError("One table serves one step size.")
        self.model, self.h = model, gaps[0] / steps
        decay = math.exp(-model.kappa * self.h)
        scale = model.xi**2 * (1 - decay) / (4 * model.kappa)
        degrees = 4 * model.kappa * model.theta / model.xi**2
        self.exact = lambda v, z: np.sqrt(np.maximum(scale * chndtrix(ndtr(z), degrees, v * decay / scale), 0))
        self.top = math.sqrt(16.0 if degrees < 0.1 else 2.5)
        roots, z = self.top * np.linspace(0, 1, 401)**1.5, np.linspace(-6.5, 6.5, 521)
        self.spline = RectBivariateSpline(roots, z, self.exact(roots[:, None]**2, z[None]))
        rng = np.random.default_rng(0)
        v, z = rng.uniform(0, 0.7, 4000), rng.standard_normal(4000)
        self.largest_error = float(np.abs(self.spline.ev(v, z) - self.exact(v * v, z)).max())

    def moments(self, normals, stride=1):
        """Conditional moments of the log-returns, as return_moments gives for scheme exact."""
        v = np.full(normals.shape[2], self.model.v0)
        means, sds = [], []
        gap = self.h * normals.shape[1]
        for block in normals:
            path = [v]
            for z in block:
                path.append(np.maximum(self.spline.ev(np.sqrt(path[-1]), np.clip(z, -6.5, 6.5)), 0)**2)
            drift, area = _trapezoid(self.model, np.array(path)[::stride], self.h * stride)
            means.append((self.model.rate - self.model.dividend) * gap + drift)
            sds.append(np.sqrt((1 - self.model.rho**2) * area))
            v = path[-1]
        return np.array(means), np.array(sds)


def run_pilot(case):
    problem = Problem(case, (100.0,) if case in HESTON else None)
    rows = []

    def record(kind, setting, **options):
        dimension, integrand = problem.smooth(**options)
        values = observations("rqmc", dimension, integrand, PILOT_N, PILOT_R, seed_for(PART_KEY["pilot"], problem.index))
        rows.append({"kind": kind, "setting": setting, "sd": values[0].std(ddof=1)})
    if problem.heston:
        for order in ORDERS:
            for variance in CONSTRUCTIONS:
                for returns in (None, "pca"):
                    record("order", [order, variance, returns], widened=0, order=order,
                           variance_construction=variance, return_construction=returns)
    else:
        for construction in CONSTRUCTIONS:
            record("order", [construction], widened=0, construction=construction)
    for count, scale in WIDTHS:
        record("width", [count, scale], widened=count, scale=scale)
    return {"n": PILOT_N, "randomisations": PILOT_R, "rows": rows}


def run_accuracy(case):
    problem = Problem(case)
    betas = problem.control_coefficients()
    sources = ("mc", "rqmc") if problem.heston else ("mc", *CONSTRUCTIONS)
    result = {"strikes": problem.strikes, "reference": problem.reference, "known": problem.known,
              "control_coefficients": betas, "observations": ACCURACY_R, "cells": []}
    shift = np.array(problem.known) - problem.reference
    table = ExactTransition(problem.model, problem.times, 1) if problem.heston else None
    for n in ACCURACY_N:
        for s, source in enumerate(sources):
            construction = source if source in CONSTRUCTIONS else "pca"
            seed = seed_for(PART_KEY["accuracy"], problem.index, n, s)
            full = observations(source, *problem.full_errors(construction, betas), n, ACCURACY_R, seed)
            errors = dict(zip(("plain", "control", "split"), full.reshape(-1, 3, ACCURACY_R).swapaxes(0, 1)))
            for name, (count, scale) in WIDE.items():
                options = dict(widened=count, scale=scale)
                errors[name] = shift[:, None] + observations(
                    source, *problem.smooth(construction, **options), n, ACCURACY_R, seed)
                if table and source == "rqmc":
                    errors[name + "-exact-law"] = shift[:, None] + observations(
                        source, *problem.smooth(moments=table.moments, **options), n, ACCURACY_R, seed)
            for method, values in errors.items():
                result["cells"] += [{"strike": k, "n": n, "source": source, "method": method, "errors": v}
                                    for k, v in zip(problem.strikes, values.tolist())]
        print(f"accuracy {case} n={n}", flush=True)
    return result


def run_bias(case):
    problem = Problem(case)
    finest = BIAS_STEPS[0]
    table = ExactTransition(problem.model, problem.times, finest)
    result = {"strikes": problem.strikes, "n": BIAS_N, "randomisations": BIAS_R,
              "table_error": table.largest_error, "rows": []}

    def moments(scheme, grid):
        if scheme == "exact":
            return lambda normals: table.moments(normals, finest // BIAS_STEPS[grid])
        return lambda normals: [np.array(x)[:, grid] for x in zip(*return_moments(
            problem.model, problem.times, BIAS_STEPS, normals.shape[2], None, scheme, normals))]
    for scheme in BIAS_SCHEMES:
        # The same points on every grid, so differences between grids are far more accurate.
        errors = []
        for grid in range(len(BIAS_STEPS)):
            dimension, integrand = problem.smooth(steps=finest, moments=moments(scheme, grid))
            values = observations("rqmc", dimension, integrand, BIAS_N, BIAS_R, seed_for(PART_KEY["bias"], problem.index))
            errors.append(values + (np.array(problem.known) - problem.reference)[:, None])
        for k, strike in enumerate(problem.strikes):
            for grid, steps in enumerate(BIAS_STEPS):
                x, d = errors[grid][k], errors[grid][k] - errors[0][k]
                result["rows"].append({"scheme": scheme, "strike": strike, "steps": steps,
                                       "bias": x.mean(), "standard_error": x.std(ddof=1) / math.sqrt(BIAS_R),
                                       "minus_finest": d.mean(),
                                       "minus_finest_standard_error": d.std(ddof=1) / math.sqrt(BIAS_R)})
        print(f"bias {case} {scheme}", flush=True)
    return result


def run_coverage(case):
    problem = Problem(case, COVERAGE_STRIKES)
    result = {"strikes": problem.strikes, "observations": COVERAGE_R, "cells": []}
    shift = np.array(problem.known) - problem.reference
    for n in COVERAGE_N:
        for name, (count, scale) in WIDE.items():
            values = shift[:, None] + observations("rqmc", *problem.smooth(widened=count, scale=scale), n, COVERAGE_R,
                                                   seed_for(PART_KEY["coverage"], problem.index, n))
            for strike, errors in zip(problem.strikes, values):
                centred = errors - errors.mean()
                result["cells"].append({
                    "strike": strike, "n": n, "method": name, **error_summary(errors),
                    "of_reference": [interval_counts(errors, size) for size in COVERAGE_BATCH_SIZES],
                    "of_own_mean": [interval_counts(centred, size) for size in COVERAGE_BATCH_SIZES]})
            print(f"coverage {case} n={n} {name}", flush=True)
    return result


PARTS = {"pilot": (run_pilot, (*GBM_CASES, *HESTON)), "accuracy": (run_accuracy, (*GBM_CASES, *HESTON)),
         "bias": (run_bias, HESTON), "coverage": (run_coverage, COVERAGE_CASES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--cases", nargs="+", choices=(*GBM_CASES, *HESTON))
    parser.add_argument("--output", type=Path, default=REPOSITORY / "results" / "rqmc-smooth-v1")
    args = parser.parse_args()
    run, cases = PARTS[args.part]
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.cases or cases:
        save(args.output, f"{args.part}-{case}", lambda: {"root_seed": ROOT_SEED, **run(case)}, HASHES)


if __name__ == "__main__":
    main()
