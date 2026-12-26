"""Do Asian options, baskets and Asian baskets follow one law in R = sd(log G) / E[V]?

    python benchmarks/basket_study.py gains --output results/baskets-v1
    python benchmarks/basket_study.py time --output results/baskets-v1       (on a quiet machine)
    python benchmarks/basket_study.py report --output results/baskets-v1     (tables, law.svg)

Puts on a spot of 100, one year, no interest. Families, each at strikes 90, 100 and 110:

    equal-N       N = 2, 5, 30 assets, every correlation in RHOS and volatility in VOLS
    asian         one stock, 12 dates, every volatility
    asian-basket  the average over 12 dates of 5 stocks, volatility 20%, every correlation
    uneven        weights 1 to 5 (over 15), volatilities 50% down to 10%, every correlation
    hedged        weights .7 and .3, correlation -.9: the second loading is negative
    spots         spots 80 to 120, volatility 20%, every correlation, textbook weights
    levelled      the same puts, geometric average with weights proportional to the forwards

Two families of 5 equal assets at the strike exp(E log G) move one variance at a time:

    fixed-L       Var(log G) = .04, E[V] from .02 down to .000625
    fixed-V       E[V] = .0025, sd(log G) from .05 to 1.6

Methods, all estimating the same put; one observation is one draw of all prices:

    plain      the payoff
    geometric  control: the geometric put, coefficient fitted on a separate pilot stream
    split      known part + remainder
    smooth     known part + remainder integrated over the direction of log G

A gain is the variance of plain divided by that of the method, cost not included. The strikes of
one model share their paths. Results are written one file per family; finished files are skipped.
"""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter, process_time
import numpy as np

from split_study import AsianPut, GBM, asian_put_reference, environment_metadata, recorded_command, stable_seed, write_json
from mcpricing.basket_reference import equal_correlation_put, two_asset_put
from mcpricing.conditioning import remainder
from mcpricing.lognormal_average import (_band, _edge, _integral, basket, geometric_put, known_part, levelled,
                                         predicted_gains, smoothed_remainder)

ROOT_SEED = 20261231
METHODS = ("plain", "geometric", "split", "smooth")
RHOS, VOLS, STRIKES = (0., .3, .6, .9, .97, .99), (.1, .2, .4), (90., 100., 110.)
MONTHLY = tuple(i/12 for i in range(1, 13))
GROUPS, BLOCK, BLOCKS, PILOT = 64, 4096, 4, 4                            # 2^20 paths, pilot of 2^14
TIMED_RHOS, TIMED_PATHS, REPEATS = (.3, .6, .9), 2**17, 16
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)


def matrix(n, rho):
    return rho+(1-rho)*np.eye(n)


def equal(n, rho, vol):
    return basket(100., np.full(n, 1/n), vol, matrix(n, rho), (1.,))


def by_variances(log_g, spread):
    """Five equal assets with Var(log G) = log_g and E[V] = spread (note, section 3)."""
    own = spread/(1-1/5)                                                 # sigma^2 (1 - rho)
    square = log_g+own*(1-1/5)
    return dict(rho=1-own/square, vol=math.sqrt(square))


def cases(family):
    """(parameters, average, strikes, reference) with reference(strike) None if there is no deterministic price."""
    unknown = lambda strike: None
    if family.startswith("equal-"):
        n = int(family[6:])
        return [(dict(rho=r, vol=v), equal(n, r, v), STRIKES, lambda k, r=r, v=v: equal_correlation_put(k, n, v, r))
                for r in RHOS for v in VOLS]
    if family == "asian":
        return [(dict(vol=v), basket(100., 1., v, 1., MONTHLY), STRIKES,
                 lambda k, v=v: asian_put_reference(GBM(volatility=v, rate=0.), AsianPut(k, MONTHLY, 1.)).price) for v in VOLS]
    if family == "asian-basket":
        return [(dict(rho=r), basket(100., np.full(5, .2), .2, matrix(5, r), MONTHLY), STRIKES, unknown) for r in RHOS]
    if family == "uneven":
        return [(dict(rho=r), basket(100., np.arange(1, 6)/15, (.5, .4, .3, .2, .1), matrix(5, r), (1.,)), STRIKES, unknown) for r in RHOS]
    if family == "hedged":
        averages = [(v, basket(100., (.7, .3), v, [[1, -.9], [-.9, 1]], (1.,))) for v in VOLS]
        return [(dict(vol=v), a, STRIKES, lambda k, a=a: two_asset_put(k, a.mean, a.covariance, a.weights)) for v, a in averages]
    if family in ("spots", "levelled"):
        averages = [(r, basket((80., 90., 100., 110., 120.), np.full(5, .2), .2, matrix(5, r), (1.,))) for r in RHOS]
        return [(dict(rho=r), levelled(a) if family == "levelled" else a, STRIKES, unknown) for r, a in averages]
    ladder = [(.04, .02/2**i) for i in range(6)] if family == "fixed-L" else [((.05*2**i)**2, .0025) for i in range(6)]
    rows = []
    for log_g, spread in ladder:
        p = by_variances(log_g, spread)
        average = equal(5, **p)
        rows.append((dict(p, log_g=log_g, spread=spread), average, (math.exp(average.centre),),
                     lambda k, p=p: equal_correlation_put(k, 5, p["vol"], p["rho"])))
    return rows


FAMILIES = ("equal-2", "equal-5", "equal-30", "asian", "asian-basket", "uneven", "hedged", "spots", "levelled", "fixed-L", "fixed-V")


def shape(average, strike):
    """d, and the mean and squared coefficient of variation of V given G = K (a quadratic form in normals)."""
    d = (math.log(strike)-average.centre)/average.sd
    w, b = average.weights, average.loadings
    rest = (average.covariance-np.outer(b, b))*w
    offset = average.mean-average.centre+(b-average.sd)*d
    mean = np.trace(rest)+w @ offset**2
    return d, mean, 2*(np.trace(rest @ rest)+2*(w*offset) @ rest @ offset)/mean**2


def coefficient(average, strike, rng):
    a, g = average.averages(average.logs(rng.standard_normal((len(average.weights), PILOT*BLOCK))))
    c = np.cov(np.maximum(strike-a, 0), np.maximum(strike-g, 0))
    return c[0, 1]/c[1, 1] if c[1, 1] else 0.


def gains(family):
    rows = []
    for index, (parameters, average, strikes, reference) in enumerate(cases(family)):
        n, count = len(average.weights), len(strikes)
        pilot, rng = (np.random.default_rng(stable_seed(ROOT_SEED, family, index, x)) for x in ("pilot", "gains"))
        beta = [coefficient(average, k, pilot) for k in strikes]
        put = [geometric_put(average, k) for k in strikes]
        # The known part is left out: it is added to the means below. This keeps small variances exact.
        sums, hits, alone = np.zeros((GROUPS, count, 4, 2)), np.zeros(count), np.zeros(count)
        for group in range(GROUPS):
            for _ in range(BLOCKS):
                logs = average.logs(rng.standard_normal((n, BLOCK)))
                a, g = average.averages(logs)
                for i, k in enumerate(strikes):
                    payoff = np.maximum(k-a, 0)
                    y = np.array([payoff-put[i], payoff-put[i]-beta[i]*(np.maximum(k-g, 0)-put[i]), remainder(k, a, g),
                                  smoothed_remainder(average, k, logs)])
                    sums[group, i] += np.stack([y.sum(axis=1), (y*y).sum(axis=1)], axis=1)
                    hits[i] += np.count_nonzero((g < k) & (k < a))
                    if family == "hedged":                               # only the piece of the band next to the strike
                        alpha, b, lower, _, _, upper = _band(average, k, logs)
                        alone[i] += k*_integral(alpha, b, _edge(alpha, b, upper, lower), np.full(BLOCK, upper)).sum()
        size, total = BLOCKS*BLOCK, sums.sum(axis=0)
        spread = lambda s, m: s[..., 1]/m-(s[..., 0]/m)**2
        variance, without = spread(total, GROUPS*size), spread(total-sums, (GROUPS-1)*size)
        for i, k in enumerate(strikes):
            quotient = lambda v: v[..., i, :1]/np.where(v[..., i, 1:] > 0, v[..., i, 1:], np.nan)
            gain, error = quotient(variance), np.sqrt((GROUPS-1)*quotient(without).var(axis=0))
            known, price = known_part(average, k), reference(k)
            estimate = total[i, :, 0]/(GROUPS*size)+np.array([put[i], put[i], known, known])
            d, at_strike, cv2 = shape(average, k)
            try:
                prediction = predicted_gains(average, k)
                ratio, predicted = prediction.ratio, prediction.gains
            except ValueError:                                           # R < 1: the leading order does not apply
                ratio, predicted = None, None
            finite = lambda x: [float(v) if math.isfinite(v) else None for v in x]
            rows.append(dict(parameters=parameters, strike=k, price=price, known_part=known, ratio=ratio, predicted=predicted, d=d,
                             ratio_at_strike=average.sd/at_strike, cv2=cv2, smallest_loading=average.loadings.min(),
                             gains=finite(gain), gain_errors=finite(error), variance=variance[i], estimate=estimate,
                             standard_error=np.sqrt(variance[i]/(GROUPS*size)), coefficient=beta[i], paths_in_band=hits[i],
                             nearest_piece_only=known+alone[i]/(GROUPS*size) if family == "hedged" else None))
    return dict(family=family, methods=METHODS, paths=GROUPS*BLOCKS*BLOCK, rows=rows)


def run_once(method, rho, key):
    """Price from nothing, everything counted: (estimate, standard error, CPU s, wall s, wall s before the first path)."""
    cpu, start, strike = process_time(), perf_counter(), 100.
    average = equal(30, rho, .2)
    average.root
    if method == "geometric":
        beta, put = coefficient(average, strike, np.random.default_rng(stable_seed(ROOT_SEED, "time", *key, "pilot"))), geometric_put(average, strike)
    known = known_part(average, strike) if method in ("split", "smooth") else 0.
    rng, setup, total = np.random.default_rng(stable_seed(ROOT_SEED, "time", *key)), perf_counter()-start, np.zeros(2)
    for _ in range(TIMED_PATHS//BLOCK):
        logs = average.logs(rng.standard_normal((30, BLOCK)))
        if method == "smooth":
            y = smoothed_remainder(average, strike, logs)
        elif method == "plain":
            y = np.maximum(strike-average.weights @ np.exp(logs), 0)
        else:
            a, g = average.averages(logs)
            y = remainder(strike, a, g) if method == "split" else np.maximum(strike-a, 0)-beta*(np.maximum(strike-g, 0)-put)
        total += y.sum(), y @ y
    mean = total[0]/TIMED_PATHS
    error = math.sqrt((total[1]/TIMED_PATHS-mean**2)/(TIMED_PATHS-1))
    return known+mean, error, process_time()-cpu, perf_counter()-start, setup


def timing(_):
    """All methods in a random order, REPEATS times, after one round that is not recorded."""
    jobs = [(m, rho, i) for m in METHODS for rho in TIMED_RHOS for i in range(REPEATS)]
    for method in METHODS:
        run_once(method, .6, ("warm", method))
    runs = [dict(zip(("method", "rho", "repeat", "estimate", "standard_error", "cpu", "wall", "setup"), (*jobs[j], *run_once(*jobs[j][:2], jobs[j]))))
            for j in np.random.default_rng(ROOT_SEED).permutation(len(jobs))]
    return dict(assets=30, volatility=.2, strike=100., paths=TIMED_PATHS, runs=runs,
                prices={str(r): equal_correlation_put(100., 30, .2, r) for r in TIMED_RHOS})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("gains", "time", "report"))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "report":
        from basket_report import report
        return report(args.output)
    for name in args.families if args.stage == "gains" else ("time",):
        path = args.output/f"{name}.json"
        if path.exists():
            continue
        start = perf_counter()
        result = (gains if args.stage == "gains" else timing)(name)
        write_json(path, dict(**result, root_seed=ROOT_SEED, command=recorded_command(), environment=environment_metadata()))
        print(f"{name} {perf_counter()-start:.0f}s", flush=True)
    print(args.stage, "complete", flush=True)


if __name__ == "__main__":
    main()
