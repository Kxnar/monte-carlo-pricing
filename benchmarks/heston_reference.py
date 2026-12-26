"""Deterministic Heston Asian prices, with the evidence for their accuracy.

    python benchmarks/heston_reference.py --case B --output results/heston-reference-v1

For each case the recursion is run at a base setting and again with every
setting refined on its own; the largest change is the stated accuracy. An
independent simulation then tests the price: the variance is drawn from its
exact noncentral chi-square law, the integrated variance between draws is
approximated by the trapezoidal rule, and the variates A, G and the geometric
puts, whose means are known exactly, act as controls. The coefficients come from
a pilot stream; one block of paths is one observation for the standard error.
"""
import argparse
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpricing.gbm import AsianPut
from mcpricing.heston import Heston, heston_geometric_put, log_geometric_transform
from mcpricing.heston_asian_reference import heston_asian_put_references
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261225
MONTHLY, DECADE = tuple(i/12 for i in range(1, 13)), tuple(i/12 for i in range(1, 121))
FANG = dict(v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)
STRIKES = (80., 100., 120.)
# model, fixings, strikes, base settings, one refinement of each setting
CASES = {
    "A": (Heston(), MONTHLY, STRIKES, dict(half_range=2.5, frequency=400., variance_nodes=40),
          (dict(frequency=800.), dict(variance_nodes=56), dict(half_range=3.5))),
    "B": (Heston(rate=0., **FANG), MONTHLY, STRIKES, dict(half_range=3., frequency=600., variance_nodes=40),
          (dict(frequency=1200.), dict(variance_nodes=56), dict(half_range=4.))),
    "C": (Heston(rate=0., v0=.04, kappa=.5, theta=.04, xi=1., rho=-.9), MONTHLY, STRIKES,
          dict(half_range=3.5, frequency=1200., variance_nodes=56, variance_max=16.),
          (dict(frequency=2400.), dict(variance_nodes=72), dict(half_range=5.), dict(variance_max=24.))),
    "D": (Heston(rate=.03, **FANG), DECADE, (60., 80., 100., 120., 140.),
          dict(half_range=6., frequency=300., variance_nodes=40),
          (dict(frequency=500.), dict(variance_nodes=56), dict(half_range=8.))),
}
GRID_STEPS = (.2, .14, .1, .07)
# Calls for case D quoted in QuantLib's test suite from Zeng and Kwok (2013), Table 4.
PUBLISHED_CALLS = (42.5990, 29.3698, 18.2360, 10.0565, 4.9609)


def simulate(case, substeps, blocks, block_paths=20000):
    model, times, strikes, _, _ = CASES[case]
    strikes, m = np.array(strikes), len(times)
    steps = np.repeat(np.diff(times, prepend=0.)/substeps, substeps)
    discount = math.exp(-model.rate*times[-1])
    mean_a = model.spot*np.mean(np.exp((model.rate-model.dividend)*np.array(times)))
    mean_g = model.spot*log_geometric_transform(model, times, [1.])[0].real
    mean_put = np.array([heston_geometric_put(model, AsianPut(k, times, times[-1])).price for k in strikes])
    df = 4*model.kappa*model.theta/model.xi**2

    def block(rng):
        v, x = np.full(block_paths, model.v0), np.zeros(block_paths)
        total, log_total = np.zeros(block_paths), np.zeros(block_paths)
        for i, dt in enumerate(steps):
            decay = math.exp(-model.kappa*dt)
            c = 2*model.kappa/(model.xi**2*(1-decay))
            new = rng.noncentral_chisquare(df, 2*c*decay*v)/(2*c)
            area = .5*dt*(v+new)
            x += ((model.rate-model.dividend)*dt+model.rho/model.xi*(new-v-model.kappa*model.theta*dt)
                  + (model.rho*model.kappa/model.xi-.5)*area
                  + np.sqrt((1-model.rho**2)*area)*rng.standard_normal(block_paths))
            v = new
            if (i+1) % substeps == 0:
                total += np.exp(x)
                log_total += x
        a, g = model.spot*total/m, model.spot*np.exp(log_total/m)
        payoff = discount*np.maximum(strikes-a[:, None], 0)
        controls = np.column_stack((a-mean_a, g-mean_g, discount*np.maximum(strikes-g[:, None], 0)-mean_put))
        return payoff, controls

    payoff, controls = block(np.random.default_rng(stable_seed(ROOT_SEED, case, substeps, "pilot")))
    design = np.column_stack((np.ones(block_paths), controls))
    beta = np.linalg.lstsq(design, payoff, rcond=None)[0][1:]
    rng = np.random.default_rng(stable_seed(ROOT_SEED, case, substeps, "evaluation"))
    means = np.array([np.mean(y-c@beta, axis=0) for y, c in (block(rng) for _ in range(blocks))])
    return means.mean(axis=0), means.std(axis=0, ddof=1)/math.sqrt(blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--grid-step", action="store_true",
                        help="only vary h, the step of the final integral, and write step-CASE.json")
    args = parser.parse_args()
    path = args.output/f"{'step' if args.grid_step else 'case'}-{args.case}.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    model, times, strikes, base, refinements = CASES[args.case]
    if args.grid_step:
        prices = {h: heston_asian_put_references(model, times, strikes, **base, h=h).prices for h in GRID_STEPS}
        change = {h: float(np.max(np.abs(np.subtract(p, prices[GRID_STEPS[-1]])))) for h, p in prices.items()}
        write_json(path, dict(case=args.case, strikes=strikes, settings=base, prices=prices, change_from_finest=change,
                              command=recorded_command(), environment=environment_metadata()))
        print(args.case, change)
        return
    runs = []
    for change in ({}, *refinements):
        start = perf_counter()
        result = heston_asian_put_references(model, times, strikes, **{**base, **change})
        runs.append(dict(changed=change, prices=result.prices, mass_error=result.mass_error,
                         forward_error=result.forward_error,
                         settings=result.settings, seconds=perf_counter()-start))
        print(args.case, change, *(f"{p:.9f}" for p in result.prices), f"{runs[-1]['seconds']:.0f}s", flush=True)
    # The finest frequency is the best single run; the ladder gives its accuracy.
    best = np.array(runs[1]["prices"])
    spread = np.max(np.abs(np.array([r["prices"] for r in runs])-np.array(runs[0]["prices"])), axis=0)
    checks = []
    for substeps in (1, 2, 4):
        mean, error = simulate(args.case, substeps, args.blocks)
        checks.append(dict(steps_per_interval=substeps, paths=args.blocks*20000, mean=mean, standard_error=error,
                           z=(mean-best)/error))
        print(args.case, substeps, "steps, z", checks[-1]["z"].round(2), "se", error.round(6), flush=True)
    record = dict(case=args.case, model=model.__dict__, feller_ratio=model.feller_ratio, fixing_times=times,
                  strikes=strikes, prices=best, largest_change=spread, runs=runs, simulation=checks,
                  root_seed=ROOT_SEED, command=recorded_command(), environment=environment_metadata())
    if args.case == "D":
        forward = model.spot*np.mean(np.exp((model.rate-model.dividend)*np.array(times)))
        calls = best+math.exp(-model.rate*times[-1])*(forward-np.array(strikes))
        record.update(calls=calls, published_calls=PUBLISHED_CALLS, difference=calls-np.array(PUBLISHED_CALLS))
        print("calls", calls.round(5), "minus published", record["difference"].round(5))
    write_json(path, record)


if __name__ == "__main__":
    main()
