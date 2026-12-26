"""What limits the variance rate of the QE coupling when the variance can reach zero?

    python benchmarks/heston_qe_coupling.py --cases B C --output FILE.json

Two suspects are changed one at a time, which leaves the law of each grid as it is or,
for the switch, within Andersen's recommended range:

quadratic    the scheme as used, a (b + z)^2, not monotone in the normal z;
monotone     the same law as the increasing function of z (quantile coupling);
switch-1     branches switch at psi = 1 instead of 1.5;
exact        exact variances shared by both grids, for comparison.

Reported per level: Var(P_l - P_{l-1}) for the arithmetic put at strike 100, and the
fitted rate beta with its standard error.
"""
import argparse
import math
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_reference import CASES
from mcpricing import heston_paths
from mcpricing.mlmc import level_rates, level_statistics
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

PATHS, LEVELS = 2**15, 5                       # 1 to 16 steps per fixing interval
VARIANTS = ("quadratic", "monotone", "switch-1", "exact")


def monotone_normal(z, b):
    """y with (b + y)^2 increasing in z and distributed as (b + Z)^2.

    Solves P((b + Z)^2 <= r^2) = Phi(z) for r by bisection; upper tails keep accuracy.
    """
    low, high = np.zeros_like(z), b+np.abs(z)+2
    target = ndtr(-z)
    for _ in range(45):
        r = 0.5*(low+high)
        above = ndtr(b-r)+ndtr(-b-r) > target
        low, high = np.where(above, r, low), np.where(above, high, r)
    return 0.5*(low+high)-b


def qe_interval(variant):
    """heston_paths._qe with one ingredient replaced."""
    original, switch = heston_paths._qe, 1.0 if variant == "switch-1" else 1.5

    def advance(model, v, h, normals):
        if variant != "monotone":
            return original(model, v, h, normals, switch)
        drift, area = np.zeros_like(v), np.zeros_like(v)
        decay = math.exp(-model.kappa*h)
        for z in normals:
            mean = model.theta+(v-model.theta)*decay
            psi = model.xi**2*(1-decay)/model.kappa*(v*decay+0.5*model.theta*(1-decay))/mean**2
            z, q = z.copy(), psi <= switch
            ratio = 2/psi[q]
            z[q] = monotone_normal(z[q], np.sqrt(ratio-1+np.sqrt(ratio*(ratio-1))))
            v, d, a = original(model, v, h, z[None])
            drift, area = drift+d, area+a
        return v, drift, area
    return advance


def sampler(case, variant):
    model, times = CASES[case][:2]
    discount = math.exp(-model.rate*times[-1])

    def sample(level, n, rng):
        grids = (2**level, 2**(level-1)) if level else (1,)
        a, _ = heston_paths.simulate_averages(model, times, grids, n, rng, "exact" if variant == "exact" else "qe")
        puts = discount*np.maximum(100-a, 0)
        return puts[0], puts[1] if level else np.zeros(n)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["B", "C"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original, results = heston_paths._qe, []
    for case in args.cases:
        for variant in VARIANTS:
            heston_paths._qe = qe_interval(variant) if variant != "exact" else original
            try:
                statistics = [level_statistics(sampler(case, variant), l, 1., PATHS,
                                               np.random.default_rng(stable_seed(20261228, case, l))) for l in range(LEVELS)]
            finally:
                heston_paths._qe = original
            beta = level_rates(statistics)[1]
            results.append(dict(case=case, variant=variant, beta=beta.value, beta_error=beta.error,
                                price=float(statistics[0].mean[0]),
                                variances=[float(s.variance[0]) for s in statistics[1:]]))
            print(case, variant, f"beta {beta.value:.2f} ({beta.error:.2f})",
                  *(f"{v:.2e}" for v in results[-1]["variances"]), flush=True)
    write_json(args.output, dict(paths=PATHS, strike=100., results=results, command=recorded_command(),
                                 environment=environment_metadata()))


if __name__ == "__main__":
    main()
