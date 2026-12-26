"""Why scrambled points gain much or little on the smoothed remainder: mean dimension and rare paths.

    python -m benchmarks.smooth_rqmc_diagnosis [--cases ...] [--output DIR]

For f(z_1, ..., z_d) the mean dimension is sum_j E[(f - f_j)^2] / (2 var f), where f_j has z_j drawn
again. It is the average size of the interactions in the variance decomposition of f, weighted by their
variance: 1 for a sum of functions of one coordinate each, d at most. Scrambled points of moderate n
remove mostly the variance of small interactions, so a value near 1 is the favourable case.

"rare_share" is the share of the variance carried by the 0.1% of paths furthest from the mean.
Independent paths, own seeds; standard errors from 32 independent batches (jackknife).
"""
import argparse
from pathlib import Path

import numpy as np

from benchmarks.rqmc_study import REPOSITORY, save, source_hashes
from benchmarks.smooth_rqmc_study import GBM_CASES, HASHES, HESTON, ROOT_SEED, Problem, seed_for

BATCHES, BATCH = 32, 4096
STREAM = 5  # after PART_KEY of the study
HASHES = {**HASHES, **source_hashes(("benchmarks/smooth_rqmc_diagnosis.py",))}


def jackknife(sums, statistic):
    """Statistic of the summed batches (functions, batches, terms) and its standard error."""
    total = sums.sum(axis=1)
    left = statistic(total[:, None] - sums)
    spread = left - left.mean(axis=1, keepdims=True)
    return statistic(total), np.sqrt((BATCHES - 1) / BATCHES * np.sum(spread**2, axis=1))


def run(case):
    problem = Problem(case)
    rows = []
    for name, options in (("smooth", {"widened": 0, "scale": 1.0}), ("smooth-wide", {})):
        dimension, integrand = problem.smooth(**options)
        rng = np.random.default_rng(seed_for(STREAM, problem.index))
        sums, values = [], []
        for _ in range(BATCHES):
            z, other = rng.standard_normal((2, BATCH, dimension))
            f = np.array(integrand(z))
            squares = []
            for j in range(dimension):
                changed = z.copy()
                changed[:, j] = other[:, j]
                squares.append(0.5 * np.sum((f - np.array(integrand(changed)))**2, axis=1))
            sums.append(np.column_stack([f.sum(axis=1), (f**2).sum(axis=1), *squares]))
            values.append(f)
        sums, values = np.array(sums).swapaxes(0, 1), np.concatenate(values, axis=1)

        def indices(t, count):
            return t[..., 2:] / (t[..., 1] - t[..., 0]**2 / count)[..., None]
        whole = BATCHES * BATCH
        mean, error = jackknife(sums, lambda t: indices(t, whole if t.ndim == 2 else whole - BATCH).sum(axis=-1))
        totals = indices(sums.sum(axis=1), whole)
        squares = np.sort((values - values.mean(axis=1, keepdims=True))**2, axis=1)
        rare = squares[:, -round(0.001 * whole):].sum(axis=1) / squares.sum(axis=1)
        rows += [{"strike": k, "method": name, "dimension": dimension, "mean_dimension": float(m), "standard_error": float(e),
                  "total_indices": t.tolist(), "rare_share": float(r)}
                 for k, m, e, t, r in zip(problem.strikes, mean, error, totals, rare)]
    return {"paths": BATCHES * BATCH, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", choices=(*GBM_CASES, *HESTON), default=(*GBM_CASES, *HESTON))
    parser.add_argument("--output", type=Path, default=REPOSITORY / "results" / "rqmc-smooth-v1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        save(args.output, f"diagnosis-{case}", lambda: {"root_seed": ROOT_SEED, **run(case)}, HASHES)


if __name__ == "__main__":
    main()
