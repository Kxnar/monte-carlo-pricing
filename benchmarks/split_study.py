"""How much noise is left after splitting off the exactly known part of an Asian put?

    python benchmarks/split_study.py variance --output results/split-v1        (also: band, bias, coverage)
    python benchmarks/split_study.py law --output results/scaling-law-v1
    python benchmarks/split_study.py table --output DIR                        (the tables of either folder)

Contracts: the five GBM cases of the workbench with more than one fixing, and the
Heston cases A to D of heston_reference.py at every strike. Methods:

    plain      the discounted payoff
    geometric  control: the geometric put
    three      controls: the geometric put, G and A
    split      mcpricing.conditioning: known part + remainder
    smooth     the same with log G integrated out of the remainder

Every method estimates the same put. The controls' coefficients come from a pilot
stream; split and smooth have none. One observation is one path. Stages:

    law        at the money without interest, at several sizes of the variance: how the gains of
               control, split and smooth scale. Under GBM also against their predictions
    variance   variance per path and its shape, one variance step per month
    band       share of paths on which the remainder of split is not zero
    bias       smooth at 1, 2 and 4 steps per month on common noise, against the reference
    coverage   95% normal intervals of split and smooth at small sample sizes

Results are written one file per stage and case; finished files are skipped.
"""
import argparse
from dataclasses import replace
from fractions import Fraction
from functools import cached_property
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_records import load_record
from heston_reference import CASES as HESTON
from mcpricing.asian import geometric_put
from mcpricing.conditioning import gbm_known_part, heston_known_part, remainder, smoothed_remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import heston_geometric_put, log_geometric_transform
from mcpricing.heston_paths import SCHEMES, return_moments
from mcpricing.scaling import predicted_gains
from mcpricing.workbench import _decode_asian, asian_cases
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261228
REFERENCES = Path(__file__).resolve().parents[1]/"results"/"heston-reference-v1"
METHODS = ("plain", "geometric", "three", "split", "smooth")
GROUPS, BLOCK = 64, 4096
GBM_CASES = {c["case_id"]: _decode_asian(c) for c in asian_cases() if len(_decode_asian(c)[1].fixing_times) > 1}
CASES = (*GBM_CASES, *HESTON)
BLOCKS_PER_GROUP = {c: 1 if c == "D" else 4 for c in CASES}             # 2^18 paths for D, 2^20 for the others
PILOT_BLOCKS = {c: 4 if c == "D" else 16 for c in CASES}
STEP_COUNTS = (4, 2, 1)
REPEATS = 1000
SAMPLE_SIZES = {c: (256, 1024) if c == "D" else (256, 1024, 4096, 16384) for c in CASES}
LAW_CONTRACT = AsianPut(100., tuple(i/12 for i in range(1, 13)), 1.)
LAW_SCALES = (1/256, 1/64, 1/16, 1/4, 1., 4.)


def scaled(model, x):
    """The Heston model whose variance process is x times that of ``model``."""
    return replace(model, v0=x*model.v0, theta=x*model.theta, xi=math.sqrt(x)*model.xi)


LAWS = {"gbm": [GBM(volatility=s, rate=0.) for s in (.05, .1, .2, .4, .6, .8)],
        **{c: [scaled(HESTON[c][0], x) for x in LAW_SCALES] for c in ("B", "C")}}


def draw(model, times, n, rng, steps=(1,), scheme="exact"):
    """Conditional moments of the log-returns, (grids, fixings, paths), and one set of normals."""
    if not isinstance(model, GBM):
        parts = [(*moments, rng.standard_normal(n)) for moments in return_moments(model, times, steps, n, rng, scheme)]
        means, sds, normals = (np.array(x) for x in zip(*parts))
        return means.swapaxes(0, 1), sds.swapaxes(0, 1), normals
    gaps, s = np.diff(times, prepend=0.)[:, None], model.volatility
    shape = (1, len(gaps), n)
    means = np.broadcast_to((model.rate-model.dividend-.5*s*s)*gaps, shape)
    return means, np.broadcast_to(s*np.sqrt(gaps), shape), rng.standard_normal(shape[1:])


def averages(spot, means, sds, normals):
    logs = np.cumsum(means+sds*normals, axis=0)
    return spot*np.exp(logs).mean(axis=0), spot*np.exp(logs.mean(axis=0))


class Problem:
    """One case at some or all of its strikes. Known means are computed when first used."""

    def __init__(self, case, strikes=None, *, backend="auto"):
        self.backend = backend
        self.case, self.heston = case, case in HESTON
        if self.heston:
            self.model, self.times, every = HESTON[case][:3]
        else:
            self.model, contract = GBM_CASES[case]
            self.times, every = contract.fixing_times, (contract.strike,)
        self.every, self.strikes = every, every if strikes is None else strikes
        self.contracts = [AsianPut(k, self.times, self.times[-1]) for k in self.strikes]
        carry = self.model.rate-self.model.dividend
        self.mean_a = self.model.spot*float(np.mean(np.exp(carry*np.array(self.times))))
        self.discount = math.exp(-self.model.rate*self.times[-1])

    @cached_property
    def prices(self):
        if not self.heston:
            return [asian_put_reference(self.model, c).price for c in self.contracts]
        recorded = json.loads((REFERENCES/f"case-{self.case}.json").read_text(encoding="utf-8"))["prices"]
        return [recorded[self.every.index(k)] for k in self.strikes]

    @cached_property
    def known(self):
        if self.heston:
            return [heston_known_part(self.model, c, backend=self.backend) for c in self.contracts]
        return [gbm_known_part(self.model, c) for c in self.contracts]

    @cached_property
    def geometric(self):
        return [heston_geometric_put(self.model, c).price if self.heston else geometric_put(self.model, c)
                for c in self.contracts]

    @cached_property
    def mean_g(self):
        if self.heston:
            return self.model.spot*log_geometric_transform(self.model, self.times, [1.])[0].real
        t, s = np.array(self.times), self.model.volatility
        return self.model.spot*math.exp((self.model.rate-self.model.dividend-.5*s*s)*t.mean()
                                        + .5*s*s*np.minimum.outer(t, t).mean())

    def rng(self, *keys):
        return np.random.default_rng(stable_seed(ROOT_SEED, self.case, *keys))

    def draw(self, n, rng, steps=(1,), scheme="exact"):
        return draw(self.model, self.times, n, rng, steps, scheme)

    def smooth(self, means, sds, normals, k):
        return self.known[k]+self.discount*smoothed_remainder(
            self.model.spot, self.strikes[k], means, sds, normals, backend=self.backend)

    def averages(self, means, sds, normals):
        return averages(self.model.spot, means, sds, normals)

    def split(self, a, g, k):
        return self.known[k]+self.discount*remainder(self.strikes[k], a, g)

    def controls(self, a, g, k):
        """Centred controls, one column each: geometric put, G, A."""
        put = self.discount*np.maximum(self.strikes[k]-g, 0)-self.geometric[k]
        return np.column_stack((put, g-self.mean_g, a-self.mean_a))

    def payoff(self, a, k):
        return self.discount*np.maximum(self.strikes[k]-a, 0)

    def pilot_averages(self, rng=None, blocks=None):
        rng = rng or self.rng("pilot")
        draws = [self.averages(*(x[0] for x in d[:2]), d[2])
                 for d in (self.draw(BLOCK, rng) for _ in range(blocks or PILOT_BLOCKS[self.case]))]
        return tuple(np.concatenate(x) for x in zip(*draws))

    def coefficients(self, rng=None, blocks=None):
        """Frozen least-squares coefficients from the pilot stream, (strikes, 2, 3)."""
        a, g = self.pilot_averages(rng, blocks)
        fitted = np.zeros((len(self.strikes), 2, 3))
        for k in range(len(self.strikes)):
            for i, columns in enumerate(([0], [0, 1, 2])):
                design = np.column_stack((np.ones(len(a)), self.controls(a, g, k)[:, columns]))
                fitted[k, i, columns] = np.linalg.lstsq(design, self.payoff(a, k), rcond=None)[0][1:]
        return fitted


def variance(case):
    problem = Problem(case)
    beta, rng, n = problem.coefficients(), problem.rng("variance"), BLOCK*BLOCKS_PER_GROUP[case]
    # Means of (y - price)^p, p = 1..4, for each group: enough for every ratio and its error.
    powers = np.zeros((GROUPS, len(problem.strikes), len(METHODS), 4))
    for group in range(GROUPS):
        for _ in range(BLOCKS_PER_GROUP[case]):
            means, sds, normals = problem.draw(BLOCK, rng)
            a, g = problem.averages(means[0], sds[0], normals)
            for k, price in enumerate(problem.prices):
                y, x = problem.payoff(a, k), problem.controls(a, g, k)
                smooth = problem.smooth(means[0], sds[0], normals, k)
                values = np.array([y, y-x @ beta[k, 0], y-x @ beta[k, 1], problem.split(a, g, k), smooth])-price
                powers[group, k] += np.stack([(values**p).sum(axis=1) for p in (1, 2, 3, 4)], axis=1)/n
    first, second, third, fourth = np.moveaxis(powers, 3, 0)

    def spread(keep):
        m1, m2 = first[keep].mean(axis=0), second[keep].mean(axis=0)
        return m2-m1**2
    everything = np.arange(GROUPS)
    total = spread(everything)
    without = np.array([spread(everything != i) for i in range(GROUPS)])
    ratios, partial = total[:, :1]/total, without[:, :, :1]/without
    error = np.sqrt((GROUPS-1)*np.mean((partial-partial.mean(axis=0))**2, axis=0))
    m1, m2, m3, m4 = (x.mean(axis=0) for x in (first, second, third, fourth))
    kurtosis = (m4-4*m1*m3+6*m1**2*m2-3*m1**4)/total**2
    se = np.sqrt(total/(GROUPS*n))
    return dict(methods=METHODS, strikes=problem.strikes, prices=problem.prices, known_parts=problem.known,
                coefficients=beta, paths=GROUPS*n, difference=m1, standard_error=se, z=m1/se, variance=total,
                reduction=ratios, reduction_error=error, kurtosis=kurtosis, group_powers=powers)


def band(case):
    problem = Problem(case)
    rng, blocks = problem.rng("band"), GROUPS*BLOCKS_PER_GROUP[case]
    hits = np.zeros(len(problem.strikes))
    for _ in range(blocks):
        means, sds, normals = problem.draw(BLOCK, rng)
        a, g = problem.averages(means[0], sds[0], normals)
        hits += [np.count_nonzero((g < k) & (k < a)) for k in problem.strikes]
    share = hits/(blocks*BLOCK)
    return dict(strikes=problem.strikes, paths=blocks*BLOCK, share=share,
                standard_error=np.sqrt(share*(1-share)/(blocks*BLOCK)))


def bias(case):
    problem, record = Problem(case), {}
    if not problem.heston:
        return dict(note="GBM returns are exact: there is no time step.")
    for scheme in SCHEMES:
        rng = problem.rng("bias", scheme)
        blocks = BLOCKS_PER_GROUP[case]
        means = np.zeros((GROUPS, len(problem.strikes), len(STEP_COUNTS)))
        for group in range(GROUPS):
            for _ in range(blocks):
                mu, sd, normals = problem.draw(BLOCK, rng, STEP_COUNTS, scheme)
                for k in range(len(problem.strikes)):
                    for i in range(len(STEP_COUNTS)):
                        means[group, k, i] += problem.smooth(mu[i], sd[i], normals, k).mean()/blocks
        error = lambda x: x.std(axis=0, ddof=1)/math.sqrt(GROUPS)
        gap = means-np.array(problem.prices)[:, None]
        change = means[:, :, 1:]-means[:, :, :1]
        record[scheme] = dict(difference=gap.mean(axis=0), standard_error=error(gap),
                              change_from_finest=change.mean(axis=0), change_error=error(change), group_means=means)
        print(case, scheme, "z", (gap.mean(axis=0)/error(gap)).round(1).tolist(), flush=True)
    return dict(strikes=problem.strikes, steps_per_interval=STEP_COUNTS, paths=GROUPS*blocks*BLOCK, schemes=record)


def coverage(case):
    problem, sizes = Problem(case), SAMPLE_SIZES[case]
    rng, largest = problem.rng("coverage"), max(sizes)
    shape = (REPEATS, len(problem.strikes), 2, len(sizes))
    means, errors = np.zeros(shape), np.zeros(shape)
    for repeat in range(REPEATS):
        parts = []
        for start in range(0, largest, BLOCK):
            mu, sd, normals = problem.draw(min(BLOCK, largest-start), rng)
            a, g = problem.averages(mu[0], sd[0], normals)
            parts.append([(problem.split(a, g, k), problem.smooth(mu[0], sd[0], normals, k))
                          for k in range(len(problem.strikes))])
        values = np.concatenate(parts, axis=2)
        for i, n in enumerate(sizes):                                    # nested samples, independent repeats
            means[repeat, :, :, i] = values[:, :, :n].mean(axis=2)
            errors[repeat, :, :, i] = values[:, :, :n].std(axis=2, ddof=1)/math.sqrt(n)
    gap = means-np.array(problem.prices)[:, None, None]
    low, high = np.mean(gap+1.96*errors < 0, axis=0), np.mean(gap-1.96*errors > 0, axis=0)
    return dict(strikes=problem.strikes, methods=METHODS[3:], sample_sizes=sizes, repeats=REPEATS,
                coverage=1-low-high, interval_below_price=low, interval_above_price=high,
                rmse=np.sqrt(np.mean(gap**2, axis=0)), mean_standard_error=errors.mean(axis=0))


def law(name):
    """Rows by total variance: sigma^2 T, or the mean of the integral of v up to T under Heston."""
    rows, strike, times = [], LAW_CONTRACT.strike, LAW_CONTRACT.fixing_times
    for i, model in enumerate(LAWS[name]):
        rng, parts = np.random.default_rng(stable_seed(ROOT_SEED, "law", name, i)), []
        for _ in range(GROUPS):
            means, sds, normals = draw(model, times, 4*BLOCK, rng)
            a, g = averages(model.spot, means[0], sds[0], normals)
            c = np.cov(np.maximum(strike-a, 0), np.maximum(strike-g, 0))
            smooth = smoothed_remainder(model.spot, strike, means[0], sds[0], normals)
            parts.append((c[0, 0], c[0, 0]-c[0, 1]**2/c[1, 1], remainder(strike, a, g).var(ddof=1), smooth.var(ddof=1)))
        total = np.sum(parts, axis=0)
        without = total-parts                                            # jackknife over groups
        partial = without[:, :1]/without[:, 1:]
        row = dict(simulated=total[0]/total[1:], simulated_error=np.sqrt((GROUPS-1)*partial.var(axis=0)))
        if name == "gbm":
            row.update(model=dict(volatility=model.volatility), total_variance=model.volatility**2*times[-1],
                       predicted=predicted_gains(model, LAW_CONTRACT).gains)
        else:
            decay = -math.expm1(-model.kappa*times[-1])/model.kappa
            row.update(model=dict(v0=model.v0, theta=model.theta, xi=model.xi, scale=LAW_SCALES[i]),
                       total_variance=model.theta*times[-1]+(model.v0-model.theta)*decay)
        rows.append(row)
        print(name, row, flush=True)
    size = np.log([r["total_variance"] for r in rows])
    slopes = {k: np.polyfit(size, np.log([r[k] for r in rows]), 1)[0] for k in ("predicted", "simulated") if k in rows[0]}
    return dict(contract=LAW_CONTRACT.__dict__, methods=("geometric", "split", "smooth"), rows=rows,
                paths=4*GROUPS*BLOCK, slopes=slopes)


def law_tables(gbm, *heston, head, number, digits):
    print("Predicted and simulated gains under GBM (jackknife standard error)")
    head("Volatility", *(f"{m}, {kind}" for m in gbm["methods"] for kind in ("predicted", "simulated")))
    for r in gbm["rows"]:
        print(f"| {r['model']['volatility']} | "+" | ".join(f"{digits(p, 4)} | {number(x, e)}" for p, x, e in
              zip(r["predicted"], r["simulated"], r["simulated_error"]))+" |")
    print("\nSimulated gains under Heston, variance process multiplied by a constant")
    head("Case", "Multiple", "total variance", *gbm["methods"])
    for case, record in zip(("B", "C"), heston):
        for r in record["rows"]:
            print(f"| {case} | {Fraction(r['model']['scale'])} | {r['total_variance']:.2g} | "
                  + " | ".join(number(x, e) for x, e in zip(r["simulated"], r["simulated_error"]))+" |")
    print("\nSlope of log gain against log total variance between neighbouring rows (standard error)")
    head("Family", "from", "to", *gbm["methods"])
    for name, record in zip(LAWS, (gbm, *heston)):
        for r, s in zip(record["rows"], record["rows"][1:]):
            step = math.log(s["total_variance"]/r["total_variance"])
            cells = [f"{math.log(y/x)/step:.2f} ({math.hypot(d/x, e/y)/step:.2f})" for x, y, d, e in
                     zip(r["simulated"], s["simulated"], r["simulated_error"], s["simulated_error"])]
            print(f"| {name} | {r['total_variance']:.2g} | {s['total_variance']:.2g} | "+" | ".join(cells)+" |")


def table(folder):
    load = lambda stage, case: load_record(folder/f"{stage}-{case}.json")
    def head(*names):
        print("\n| "+" | ".join(names)+" |\n|"+"---|"*2+"---:|"*(len(names)-2))
    def digits(x, n):
        return f"{float(f'{x:.{n}g}'):,.0f}" if x >= 99.5 else f"{x:.{n}g}"
    def number(x, e):
        """x to the digits its standard error supports, at least two, and the error."""
        return f"{digits(x, max(2, 1+math.floor(math.log10(x))-math.floor(math.log10(e))))} ({digits(e, 2)})"

    if (folder/"law-gbm.json").exists():
        return law_tables(*(load("law", name) for name in LAWS), head=head, number=number, digits=digits)
    print("Predicted and simulated gains on the five GBM contracts (jackknife standard error)")
    head("Case", *(f"{m}, {kind}" for m in ("geometric", "split", "smooth") for kind in ("predicted", "simulated")))
    for case, (model, contract) in GBM_CASES.items():
        r = load("variance", case)
        print(f"| {case} | "+" | ".join(f"{digits(p, 4)} | {number(r['reduction'][0][i], r['reduction_error'][0][i])}"
              for p, i in zip(predicted_gains(model, contract).gains, (1, 3, 4)))+" |")

    print("\nVariance of plain Monte Carlo divided by variance of each method (jackknife standard error)")
    head("Case", "K", *METHODS[1:], "kurtosis of smooth")
    for case in CASES:
        r = load("variance", case)
        for k, strike in enumerate(r["strikes"]):
            print(f"| {case} | {strike:.0f} | "+" | ".join(number(x, e) for x, e in
                  zip(r["reduction"][k][1:], r["reduction_error"][k][1:]))+f" | {r['kurtosis'][k][4]:,.0f} |")
    zs = np.array([z for case in CASES for row in load("variance", case)["z"] for z in row])
    print(f"\n(mean - reference) / standard error: {len(zs)} values, largest {abs(zs).max():.2f}, "
          f"{np.sum(abs(zs) > 1.96)} beyond 1.96")

    for title, value, error in (
            ("Bias of smooth at 1 step per month: difference from the reference", "difference", "standard_error"),
            ("The same prices minus those at 4 steps per month on common noise", "change_from_finest", "change_error")):
        print(f"\n{title} (standard error)")
        head("Case", "K", *SCHEMES)
        for case in HESTON:
            r = load("bias", case)
            for k, strike in enumerate(r["strikes"]):
                cells = [(s[value][k][-1], s[error][k][-1]) for s in (r["schemes"][x] for x in SCHEMES)]
                print(f"| {case} | {strike:.0f} | "+" | ".join(f"{d:.1e} ({e:.1e})" for d, e in cells)+" |")

    print("\nCoverage of nominal 95% intervals, in percent, by number of paths")
    sizes = SAMPLE_SIZES["A"]
    head("Case", "K", *(f"{m} {n}" for m in METHODS[3:] for n in sizes), "paths in the band per 10,000")
    for case in CASES:
        r, share = load("coverage", case), load("band", case)["share"]
        for k, strike in enumerate(r["strikes"]):
            cells = [f"{100*c:.1f}" if n in r["sample_sizes"] else "" for m in r["coverage"][k]
                     for n, c in zip(sizes, m+[0]*(len(sizes)-len(m)))]
            print(f"| {case} | {strike:.0f} | "+" | ".join(cells)+f" | {1e4*share[k]:.3g} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("law", "variance", "band", "bias", "coverage", "table"))
    parser.add_argument("--cases", nargs="+", choices=(*CASES, "gbm"), help="default: all of the stage")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "table":
        return table(args.output)
    stages = dict(law=law, variance=variance, band=band, bias=bias, coverage=coverage)
    for case in args.cases or (LAWS if args.stage == "law" else CASES):
        path = args.output/f"{args.stage}-{case}.json"
        if path.exists():
            continue
        start = perf_counter()
        result = stages[args.stage](case)
        write_json(path, dict(stage=args.stage, case=case, **result, root_seed=ROOT_SEED,
                              command=recorded_command(), environment=environment_metadata()))
        print(f"{args.stage} {case} {perf_counter()-start:.0f}s", flush=True)
    print(args.stage, "complete", flush=True)


if __name__ == "__main__":
    main()
