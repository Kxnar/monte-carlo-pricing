"""Record hedge direction across monitoring frequencies and path budgets."""
from dataclasses import replace
from functools import partial
import json
import math
from pathlib import Path

import numpy as np

from mcpricing.barrier import (
    DownAndOutPut, barrier_put_reference, naive_pathwise_bias_reference,
    estimate_naive_pathwise, estimate_central_fd, estimate_likelihood_ratio,
    estimate_one_step_survival, estimate_oss_conditional, tune_central_fd,
)
from mcpricing.gbm import GBM

BARRIERS = (60, 65, 70, 75, 80, 85, 90, 92, 94, 96, 98, 99)
VOLS = (10, 15, 20, 25, 30, 35, 40, 50)
N, REPEATS = 4096, 32
MODEL = GBM(100, .03, .01, .25)
PUT = DownAndOutPut(110, 98, (1.,), 1.)


def terminal_integrals(m=MODEL, put=PUT):
    """Separate implementation using the terminal density on the payoff interval."""
    from scipy.integrate import quad
    if put.monitoring_times != (put.maturity,):
        raise ValueError("This check is only for one observation")
    t = put.maturity
    sd = m.volatility*math.sqrt(t)
    mean = (m.rate-m.dividend)*t-.5*sd**2

    def integrate(spot, kind):
        def term(s):
            z = (math.log(s/spot)-mean)/sd
            pdf = math.exp(-.5*z*z-m.rate*t)/(s*sd*math.sqrt(2*math.pi))
            if kind == "naive":
                return -pdf*s/spot
            weight = z/(spot*sd) if kind == "score" else 1.
            return pdf*(put.strike-s)*weight
        return quad(term, put.barrier, put.strike, epsabs=1e-14, epsrel=1e-13)[0]

    h = .001
    return dict(score=integrate(m.spot, "score"), naive=integrate(m.spot, "naive"),
                price_bump=(integrate(m.spot+h, "price")-integrate(m.spot-h, "price"))/(2*h))


def check(model, put):
    ref = naive_pathwise_bias_reference(model, put)
    h = .001

    def price(s, b):
        return barrier_put_reference(replace(model, spot=s), replace(put, barrier=b)).price

    s, b = model.spot, put.barrier
    delta = (price(s+h, b)-price(s-h, b))/(2*h)
    # Homogeneity of the survival indicator gives the missing boundary term.
    boundary = -(b/s)*(price(s, b+h)-price(s, b-h))/(2*h)
    errors = [ref.refinement, abs(ref.true_delta-delta), abs(ref.missing_delta-boundary)]
    if max(errors) > 1e-7 or abs(ref.true_delta) <= max(errors):
        raise ArithmeticError(f"Unresolved reference at {model}, {put}: {errors}")
    return ref, errors


def methods(model, put, seed):
    pilot = tune_central_fd(model, put, target_paths=N, pilot_paths=8192, seed=seed)
    fd = partial(estimate_central_fd, bump_spot=pilot.bump_spot, bump_vol=pilot.bump_vol)
    return (estimate_naive_pathwise, fd, estimate_likelihood_ratio,
            estimate_one_step_survival, estimate_oss_conditional), pilot.bump_spot


def score(runs, target):
    """Opposite signs, zeros and intervals excluding zero on the wrong side."""
    delta, se = np.array([(r.delta, r.delta_se) for r in runs]).T
    if not (np.isfinite(delta).all() and np.isfinite(se).all() and (se >= 0).all()):
        raise ArithmeticError("Invalid estimate")
    signed = delta*np.sign(target)
    return [int((signed < 0).sum()), int((signed == 0).sum()),
            int((signed+1.96*se < 0).sum()), round(float(np.mean((delta-target)**2)**.5), 9)]


def study():
    independent = terminal_integrals()
    ref, _ = check(MODEL, PUT)
    if max(abs(independent["score"]-ref.true_delta),
           abs(independent["price_bump"]-ref.true_delta),
           abs(independent["naive"]-ref.expected_naive_delta)) > 1e-9:
        raise ArithmeticError("Headline not confirmed")
    rows, trace, checks = [], [], []
    for count in (1, 4):
        for vol in VOLS:
            model = replace(MODEL, volatility=vol/100)
            for barrier in BARRIERS:
                put = DownAndOutPut(110, barrier, tuple(i/count for i in range(1, count+1)), 1.)
                ref, errors = check(model, put)
                checks.append(errors)
                j = len(rows)
                estimators, bump = methods(model, put, 10000+j)
                values = []
                for estimate in estimators:
                    runs = [estimate(model, put, n_paths=N, seed=20000+j*REPEATS+k)
                            for k in range(REPEATS)]
                    values.append(score(runs, ref.true_delta))
                rows.append(dict(count=count, vol=vol, barrier=barrier, delta=ref.true_delta,
                                 naive=ref.expected_naive_delta, bump=bump, scores=values))
                if model == MODEL and put == PUT:
                    for n in (4**i for i in range(4, 11)):
                        samples = [fn(model, put, n_paths=n, seed=314159) for fn in estimators]
                        trace.append(dict(n=n, estimates=[[r.delta, r.delta_se] for r in samples]))
    return dict(paths=N, repeats=REPEATS, independent=independent,
                max_errors=np.max(checks, axis=0).tolist(), trace=trace, rows=rows)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = study()
    # One record per contract to make changes reviewable. This is also the offline demo input.
    rows = data.pop("rows")
    lines = [json.dumps(row, allow_nan=False, separators=(",", ":")) for row in rows]
    args.output.write_text("const experiment = "+json.dumps(data, indent=2, allow_nan=False)[:-1]
                           +', "rows": [\n'+",\n".join(lines)+"\n]};\n", encoding="utf-8")
    for count in (1, 4):
        grid = [r for r in rows if r["count"] == count]
        scores = np.array([r["scores"] for r in grid])
        print(count, "checks,", sum(r["delta"]*r["naive"] < 0 for r in grid), "sign reversals")
        print("Per method: opposite signs, zeros, intervals wholly wrong, pooled RMSE")
        print(np.column_stack((scores[:, :, :3].sum(axis=0),
                               np.mean(scores[:, :, 3]**2, axis=0)**.5)))
