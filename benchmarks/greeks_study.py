"""Do the gains of the control, the split and the smoothed split survive differentiation?

    python benchmarks/greeks_study.py variance --output results/split-greeks-v1     (also: law, accuracy, repeat, again, coverage)
    python benchmarks/greeks_study.py report --output results/split-greeks-v1       (tables and gains.svg)

Price, delta, gamma and vega (a relative change of all volatilities) of an arithmetic Asian put, by

    plain      derivative of the payoff on each path; gamma: that delta times the score of the first return
    control    the same, corrected by the same Greek of the geometric put with the best coefficient
    split      known part + remainder, differentiated through the density of the returns (scores)
    smooth     mcpricing.split_greeks: known part + derivatives of the smoothed remainder

A gain is the variance of plain over that of the method, per path. Stages:

    law        GBM at volatilities 5% to 80%, strike -1, 0 and 1 standard deviations of log G from its
               mean; Heston B and C at the money with the variance times 1/256 to 4
    variance   the 19 contracts of split_study.py
    accuracy   smooth against the deterministic references of the same 19 contracts; under Heston with
               1 and 4 variance steps between fixings, to separate the time-stepping bias from the rest
    repeat     400 fresh samples of 16,384 paths for each GBM contract, whose references are exact:
               the z-scores should have mean 0 and mean square 1 (added after accuracy had been seen)
    again      case B, strike 80, 4 steps with 8 new seeds: accuracy had z = -2.8 and -3.2 there (added later)
    coverage   95% normal intervals of smooth at 1,024 and 4,096 paths, 2,000 repeats (500 in case D)

One file per stage and case; finished files are skipped.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from split_study import (BLOCK, BLOCKS_PER_GROUP, CASES, GBM_CASES, GROUPS, HESTON, LAW_CONTRACT, LAW_SCALES, LAWS, Problem,
                         draw)
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut
from mcpricing.scaling import predicted_gains
from mcpricing.split_greeks import price_with_greeks, remainder_derivatives, scale_moments, scaled
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261231
GREEKS, METHODS = ("price", "delta", "gamma", "vega"), ("control", "split", "smooth")
POSITIONS = (-1., 0., 1.)
REPEATS, SIZES = {c: 500 if c == "D" else 2000 for c in CASES}, (1024, 4096)


def to_greeks(rows, spot):
    """(value, d/du, d2/du2, scale) with u = log S_0 to (price, delta, gamma, vega)."""
    value, first, second, scale = rows
    return np.array([value, first/spot, (second-first)/spot**2, scale])


def observations(model, strike, times, means, sds, normals):
    """Undiscounted, shape (plain, geometric, split, smooth) x (price, delta, gamma, vega) x paths."""
    spot, gaps = model.spot, np.diff(times, prepend=0.)
    scale_means, scale_sds = scale_moments(model, gaps, means, sds)
    moved = np.cumsum(scale_means+scale_sds*normals, axis=0)
    logs = np.cumsum(means+sds*normals, axis=0)
    stocks = spot*np.exp(logs)
    a, g = stocks.mean(axis=0), spot*np.exp(logs.mean(axis=0))
    score = normals[0]/sds[0]                                           # of a shift of every log-price
    paths = []
    for average, slope in ((a, (stocks*moved).mean(axis=0)), (g, g*moved.mean(axis=0))):
        paid = 1.*(average < strike)
        paths.append(to_greeks([paid*(strike-average), -paid*average, -paid*average*score, -paid*slope], spot))
    rest = np.where(g < strike, np.maximum(a-strike, 0), 0)
    scale_score = ((scale_means*normals+scale_sds*(normals**2-1))/sds).sum(axis=0)
    paths.append(to_greeks([rest, rest*score, rest*(score**2-1/sds[0]**2), rest*scale_score], spot))
    paths.append(to_greeks(remainder_derivatives(spot, strike, means, sds, normals, scale_means, scale_sds), spot))
    return np.array(paths)


def gains(parts):
    """Gains and jackknife errors from second moments about zero and means, one entry per group."""
    def ratio(total):
        mean, second = total[..., 4, :4], total[..., :4, :4]            # greeks x methods, greeks x methods x methods
        c = second-mean[..., :, None]*mean[..., None, :]
        plain = c[..., 0, 0]
        return np.stack((plain/(plain-c[..., 0, 1]**2/c[..., 1, 1]), plain/c[..., 2, 2], plain/c[..., 3, 3]), axis=-1)
    without = np.array([ratio((parts.sum(axis=0)-p)/(GROUPS-1)) for p in parts])
    return ratio(parts.mean(axis=0)), np.sqrt((GROUPS-1)*without.var(axis=0))


def simulate(model, strike, times, blocks, rng):
    """Moments per group, (groups, greeks, 5, 4): second moments of the four columns, then their means."""
    parts = np.zeros((GROUPS, 4, 5, 4))
    for group in range(GROUPS):
        for _ in range(blocks):
            means, sds, normals = draw(model, times, BLOCK, rng)
            x = observations(model, strike, times, means[0], sds[0], normals)
            parts[group, :, :4] += np.einsum("igp,jgp->gij", x, x)/(BLOCK*blocks)
            parts[group, :, 4] += x.mean(axis=2).T/blocks
    return parts


def problems(stage, name):
    """(label, model, contract) for one file."""
    if stage != "law":
        problem = Problem(name)
        return [(k, problem.model, c) for k, c in zip(problem.strikes, problem.contracts)]
    if name != "gbm":
        return [(x, m, LAW_CONTRACT) for x, m in zip(LAW_SCALES, LAWS[name])]
    rows, times = [], np.array(LAW_CONTRACT.fixing_times)
    for x in POSITIONS:
        for model in LAWS["gbm"]:
            s = model.volatility
            log_strike = math.log(model.spot)-.5*s*s*times.mean()+x*s*math.sqrt(np.minimum.outer(times, times).mean())
            rows.append(((x, s), model, AsianPut(math.exp(log_strike), LAW_CONTRACT.fixing_times, 1.)))
    return rows


def variance(name, stage="variance"):
    rows, blocks = [], BLOCKS_PER_GROUP.get(name, 4) if stage == "variance" else 4
    for i, (label, model, contract) in enumerate(problems(stage, name)):
        rng = np.random.default_rng(stable_seed(ROOT_SEED, stage, name, i))
        gain, error = gains(simulate(model, contract.strike, contract.fixing_times, blocks, rng))
        ratio = predicted_gains(model, contract, n_paths=4096 if name == "D" else 32768, seed=1).ratio
        rows.append(dict(label=label, strike=contract.strike, ratio=ratio, gains=gain, errors=error))
        print(stage, name, label, gain.round(1).tolist(), flush=True)
    return dict(greeks=GREEKS, methods=METHODS, paths=GROUPS*blocks*BLOCK, rows=rows)


def references(model, contracts, case):
    """Per strike: the four numbers without simulation, and the change when the step of vega's difference is halved."""
    if case in GBM_CASES:
        r = asian_put_reference(model, contracts[0])
        return [([r.price, r.delta, r.gamma, r.vega*model.volatility], None)]
    from heston_reference import CASES as RECORDED                      # the settings of results/heston-reference-v1
    from mcpricing.heston_asian_reference import heston_asian_put_references
    run = lambda m: heston_asian_put_references(m, contracts[0].fixing_times, [c.strike for c in contracts], **RECORDED[case][3])
    r, p = run(model), {j: np.array(run(scaled(model, math.exp(.01*j))).prices) for j in (-4, -2, -1, 1, 2, 4)}
    fine, coarse = ((8*(p[j]-p[-j])-(p[2*j]-p[-2*j]))/(12*.01*j) for j in (1, 2))
    return [(list(row[:4]), abs(row[3]-row[4])) for row in zip(r.prices, r.deltas, r.gammas, fine, coarse)]


def accuracy(name):
    rows, n, cases = [], BLOCK*GROUPS*BLOCKS_PER_GROUP[name], problems("accuracy", name)
    exact = references(cases[0][1], [contract for _, _, contract in cases], name)
    for i, ((label, model, contract), (reference, moved)) in enumerate(zip(cases, exact)):
        for steps in (1,) if name in GBM_CASES else (1, 4):
            seed = stable_seed(ROOT_SEED, "accuracy", name, i, *([steps] if steps > 1 else []))
            estimate = price_with_greeks(model, contract, n_paths=n, seed=seed, steps=steps)
            values = np.array([getattr(estimate, g) for g in GREEKS])
            z = (values-reference)/estimate.standard_errors
            rows.append(dict(strike=label, steps=steps, estimate=values, standard_errors=estimate.standard_errors,
                             reference=reference, vega_reference_change=moved, known=estimate.known, z=z))
            print("accuracy", name, label, steps, z.round(2).tolist(), flush=True)
    return dict(greeks=GREEKS, paths=n, rows=rows)


def repeat(name, samples=400, n=2**14):
    _, model, contract = problems("repeat", name)[0]
    [(reference, _)] = references(model, [contract], name)
    z = []
    for i in range(samples):
        e = price_with_greeks(model, contract, n_paths=n, seed=stable_seed(ROOT_SEED, "repeat", name, i))
        z.append((np.array([getattr(e, g) for g in GREEKS])-reference)/e.standard_errors)
    print("repeat", name, np.mean(z, axis=0).round(3).tolist(), np.mean(np.square(z), axis=0).round(3).tolist(), flush=True)
    return dict(greeks=GREEKS, paths=n, samples=samples, mean=np.mean(z, axis=0), mean_square=np.mean(np.square(z), axis=0),
                beyond=np.mean(np.abs(z) > 1.96, axis=0))


def again(name, seeds=8):
    _, model, contract = problems("again", name)[0]
    [(reference, _), *_] = references(model, [contract], name)
    runs = [price_with_greeks(model, contract, n_paths=2**20, seed=stable_seed(ROOT_SEED, "again", name, i), steps=4)
            for i in range(seeds)]
    off = np.array([[getattr(e, g) for g in GREEKS] for e in runs])-reference
    errors = np.array([e.standard_errors for e in runs])
    pooled = off.mean(axis=0)/np.sqrt(np.sum(errors**2, axis=0))*seeds
    print("again", name, np.round(off/errors, 2).tolist(), pooled.round(2).tolist(), flush=True)
    return dict(greeks=GREEKS, paths=2**20, strike=contract.strike, steps=4, z=off/errors, pooled=pooled)


def coverage(name):
    """How often the 95% interval holds the mean of a long run: the time-stepping bias is not the subject here."""
    rows = []
    for i, (label, model, contract) in enumerate(problems("coverage", name)):
        rng = np.random.default_rng(stable_seed(ROOT_SEED, "coverage", name, i))
        gaps, times, largest = np.diff(contract.fixing_times, prepend=0.), contract.fixing_times, max(SIZES)
        means, errors = np.zeros((2, REPEATS[name], len(SIZES), 4))
        for repeat in range(REPEATS[name]):
            mu, sd, normals = draw(model, times, largest, rng)
            x = to_greeks(remainder_derivatives(model.spot, contract.strike, mu[0], sd[0], normals,
                                                *scale_moments(model, gaps, mu[0], sd[0])), model.spot)
            for j, n in enumerate(SIZES):
                means[repeat, j], errors[repeat, j] = x[:, :n].mean(axis=1), x[:, :n].std(axis=1, ddof=1)/math.sqrt(n)
        truth = means[:, -1].mean(axis=0)
        rows.append(dict(strike=label, coverage=np.mean(np.abs(means-truth) < 1.96*errors, axis=0)))
        print("coverage", name, label, rows[-1]["coverage"].tolist(), flush=True)
    return dict(greeks=GREEKS, sizes=SIZES, repeats=REPEATS[name], rows=rows)


def report(folder):
    from split_figures import LINES, finish, handle, plt
    load = lambda stage, name: json.loads((folder/f"{stage}-{name}.json").read_text(encoding="utf-8"))
    laws = {name: load("law", name)["rows"] for name in LAWS}
    contracts = {name: load("variance", name)["rows"] for name in CASES}
    cell = lambda x, e: f"{float(f'{x:.3g}'):,.4g} ({100*e/x:.0f}%)" if x > 1e-9 else "none"     # an infinite variance
    for title, data in (("Law", laws), ("Contracts", contracts)):
        print(f"\n{title}: gain (standard error)\n\n| case | label | R | "
              + " | ".join(f"{g}, {m}" for g in GREEKS for m in METHODS)+" |\n|---|---|"+"---:|"*13)
        for name, rows in data.items():
            for row in rows:
                print(f"| {name} | {row['label']} | {row['ratio']:.3g} | "+" | ".join(
                    cell(x, e) for gain, error in zip(row["gains"], row["errors"]) for x, e in zip(gain, error))+" |")
    families = [("gbm", f"GBM, strike at {x:+.0f}", [r for r in laws["gbm"] if r["label"][0] == x]) for x in POSITIONS]
    families += [(name, f"Heston {name}", laws[name]) for name in ("B", "C")]
    print("\nPower of R from a straight line through the logarithms of each family\n\n| family | "
          + " | ".join(f"{g}, {m}" for g in GREEKS for m in METHODS)+" |\n|---|"+"---:|"*12)
    for _, title, rows in families:
        x, y = np.log([r["ratio"] for r in rows]), np.log([r["gains"] for r in rows]).reshape(len(rows), -1)
        print(f"| {title} | "+" | ".join(f"{b:.2f}" if seen else "none" for b, seen in
                                         zip(np.polyfit(x, y, 1)[0], np.all(y > math.log(1e-9), axis=0)))+" |")
    checked = [(name in GBM_CASES, r["steps"], r["z"], np.subtract(r["estimate"], r["reference"])/r["reference"])
               for name in CASES for r in load("accuracy", name)["rows"]]
    print("\nAgainst the references: largest |z|, number beyond 1.96, mean square of z, largest relative difference")
    for title, gbm, steps in (("GBM", True, 1), ("Heston, 1 step", False, 1), ("Heston, 4 steps", False, 4)):
        z, off = (np.array([r[k] for r in checked if r[:2] == (gbm, steps)]) for k in (2, 3))
        for i, g in enumerate(GREEKS):
            print(f"{title}, {g}: {abs(z[:, i]).max():.2f}, {np.sum(abs(z[:, i]) > 1.96)} of {len(z)}, "
                  f"{np.mean(z[:, i]**2):.2f}, {abs(off[:, i]).max():.1e}")
    print("\nRepeats against the exact references: mean of z, mean square of z, share beyond 1.96\n")
    for name in GBM_CASES:
        r = load("repeat", name)
        print(f"{name}: "+"; ".join(f"{g} {a:+.2f}, {b:.2f}, {100*c:.1f}%"
                                    for g, a, b, c in zip(GREEKS, r["mean"], r["mean_square"], r["beyond"])))
    r = load("again", "B")
    print(f"\nCase B, strike 80, 4 steps, {len(r['z'])} new seeds: z of the pooled estimate "
          +", ".join(f"{g} {z:+.2f}" for g, z in zip(GREEKS, r["pooled"])))
    held = [(name, r["strike"], r["coverage"]) for name in CASES
            if (folder/f"coverage-{name}.json").exists() for r in load("coverage", name)["rows"]]       # D was not finished
    print("\nCoverage of 95% intervals, % \n\n| case | strike | "+" | ".join(f"{g}, {n}" for n in SIZES for g in GREEKS)+" |\n|---|"+"---:|"*9)
    for name, strike, c in held:
        print(f"| {name} | {strike:.0f} | "+" | ".join(f"{100*x:.1f}" for row in c for x in row)+" |")

    rows = [r for rows in (*laws.values(), *contracts.values()) for r in rows]
    x, y = np.array([r["ratio"] for r in rows]), np.array([r["gains"] for r in rows])
    figure, axes = plt.subplots(1, 4, figsize=(11, 4.2), sharex=True, sharey=True)
    ends = np.array([x.min(), x.max()])
    for i, (axis, greek) in enumerate(zip(axes, GREEKS)):
        for k, (method, power) in enumerate(zip(("geometric", "split", "smooth"), ((2, 3, 4) if greek == "price" else (1, 3, 4)))):
            colour, marker, _ = LINES[method]
            seen = y[:, i, k] > 1e-2                                    # split: vega in case C has none, see the table
            axis.loglog(ends, np.exp(np.mean(np.log((y[:, i, k]/x**power)[seen])))*ends**power, color=colour, lw=1.5, ls="--")
            axis.loglog(x[seen], y[seen, i, k], marker, color=colour, ms=5.5, markeredgecolor="white", markeredgewidth=.8)
        axis.set_title(greek, loc="left", fontsize=10, color="#191919")
        axis.set_xlabel("R")
        axis.minorticks_off()
    axes[0].set_ylabel("times less variance per path")
    finish(figure, [handle(m, ls="") for m in ("geometric", "split", "smooth")], folder/"gains.svg")


STAGES = {"law": (lambda name: variance(name, "law"), tuple(LAWS)), "variance": (variance, CASES),
          "accuracy": (accuracy, CASES), "repeat": (repeat, tuple(GBM_CASES)),
          "again": (again, ("B",)), "coverage": (coverage, CASES)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=(*STAGES, "report"))
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "report":
        return report(args.output)
    function, names = STAGES[args.stage]
    for name in args.cases or names:
        path = args.output/f"{args.stage}-{name}.json"
        if not path.exists():
            start = perf_counter()
            write_json(path, dict(**function(name), root_seed=ROOT_SEED, command=recorded_command(),
                                  environment=environment_metadata()))
            print(f"{args.stage} {name} {perf_counter()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
