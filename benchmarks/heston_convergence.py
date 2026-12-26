"""Weak error of the three schemes for quantities with exact values, one-year horizon.

    python benchmarks/heston_convergence.py --cases A B C --output FILE.json

One observation is one path, stepped at 4, 8, ..., 128 steps per year from the same
randomness. Quantities: S_T against the forward, v_T against its mean, and the
discounted European put at strike 100 against the transform. The weak order is fitted
to the means of the differences between neighbouring grids, which fall at the same
rate as the bias and are less noisy; differences within three standard errors of zero
are left out, and fewer than three left count as "not resolved".
"""
import argparse
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_reference import CASES
from mcpricing.asian import _Moments
from mcpricing.gbm import AsianPut
from mcpricing.heston import heston_geometric_put
from mcpricing.heston_paths import SCHEMES, _euler, _qe, _trapezoid, exact_variance
from mcpricing.mlmc import fit_rate
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

STEPS = (128, 64, 32, 16, 8, 4)
QUANTITIES = ("S_T", "v_T", "European put")
PATHS, BLOCK = 2**20, 4096


def observations(model, scheme, rng):
    """Columns: the three quantities on each grid, finest grid first."""
    finest, columns = STEPS[0], []
    start, discount = np.full(BLOCK, model.v0), math.exp(-model.rate)
    if scheme == "exact":
        path = exact_variance(model, start, 1/finest, finest, rng)
    else:
        normals = rng.standard_normal((finest, BLOCK))
    z = rng.standard_normal(BLOCK)
    for n in STEPS:
        stride = finest//n
        if scheme == "exact":
            v = path[-1]
            drift, area = _trapezoid(model, path[::stride], 1/n)
        else:
            grouped = normals.reshape(n, stride, BLOCK).sum(axis=1)/math.sqrt(stride)
            v, drift, area = (_euler if scheme == "euler" else _qe)(model, start, 1/n, grouped)
        stock = model.spot*np.exp(model.rate-model.dividend+drift+np.sqrt((1-model.rho**2)*area)*z)
        columns += [stock, v, discount*np.maximum(100-stock, 0)]
    return np.column_stack(columns)


def study(case, scheme):
    model = CASES[case][0]
    exact = (model.spot*math.exp(model.rate-model.dividend),
             model.theta+(model.v0-model.theta)*math.exp(-model.kappa),
             heston_geometric_put(model, AsianPut(100., (1.,), 1.)).price)
    moments = _Moments(3*len(STEPS))
    rng = np.random.default_rng(stable_seed(20261229, case, scheme))
    for _ in range(PATHS//BLOCK):
        moments.update(observations(model, scheme, rng))
    mean, covariance = moments.mean.reshape(-1, 3), moments.covariance
    for q, name in enumerate(QUANTITIES):
        index = q+3*np.arange(len(STEPS))
        variance = covariance[np.ix_(index, index)]
        errors = np.sqrt(np.diag(variance)/moments.n)
        change = mean[:-1, q]-mean[1:, q]
        change_error = np.sqrt([(variance[i, i]+variance[i+1, i+1]-2*variance[i, i+1])/moments.n
                                for i in range(len(STEPS)-1)])
        rate = fit_rate(np.log2(STEPS[:-1]), change, change_error)
        resolved = not math.isnan(rate.value)
        yield dict(case=case, scheme=scheme, quantity=name, exact=exact[q], steps=STEPS, bias=mean[:, q]-exact[q],
                   standard_error=errors, change=change, change_error=change_error,
                   weak_order=rate.value if resolved else None, weak_order_error=rate.error if resolved else None,
                   levels_used=len(rate.levels))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", choices=tuple("ABC"), default=list("ABC"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for case in args.cases:
        for scheme in SCHEMES:
            for row in study(case, scheme):
                rows.append(row)
                order = "not resolved" if row["weak_order"] is None else \
                    f"{row['weak_order']:.2f} ({row['weak_order_error']:.2f})"
                print(case, scheme, row["quantity"], "order", order, "| bias/SE",
                      *(f"{b:+.5f}/{e:.5f}" for b, e in zip(row["bias"][::-1], row["standard_error"][::-1])), flush=True)
    write_json(args.output, dict(paths=PATHS, results=rows, command=recorded_command(), environment=environment_metadata()))


if __name__ == "__main__":
    main()
