"""Predict the gains of the three estimators, then compare with the simulations on record.

    python benchmarks/gain_predictions.py run --output results/gain-predictions-v1
    python benchmarks/gain_predictions.py report --output results/gain-predictions-v1

``run`` writes one file per family without looking at any simulated price: the volatility or
variance ladders of split_study.py (law), and every contract of its variance stage. ``report``
reads the simulated gains from results/scaling-law-v1 and results/split-v1, prints the tables and
draws law.svg and contracts.svg. The fixed numbers of variance paths are in PATHS.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

from split_figures import LINES, finish, handle, plt
from split_study import CASES, GBM_CASES, HESTON, LAWS, LAW_CONTRACT, LAW_SCALES, AsianPut
from mcpricing.scaling import predicted_gains
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261230
RESULTS = Path(__file__).resolve().parents[1]/"results"
METHODS = ("geometric", "split", "smooth")
PATHS = {"law": 2**19, "D": 2**15, "other": 2**19}
LADDERS = {"gbm": "Black-Scholes, volatility 5% to 80%", "B": "Heston B, variance × 1/256 to 4",
           "C": "Heston C, variance × 1/256 to 4"}


def problems(name):
    """(label, model, contract) for a family: "law-gbm", "law-B", "law-C" or a case of split_study."""
    if name.startswith("law-"):
        models = LAWS[name[4:]]
        labels = [m.volatility for m in models] if name == "law-gbm" else LAW_SCALES
        return [(x, m, LAW_CONTRACT) for x, m in zip(labels, models)]
    if name in GBM_CASES:
        model, contract = GBM_CASES[name]
        return [(contract.strike, model, contract)]
    model, times, strikes = HESTON[name][:3]
    return [(k, model, AsianPut(k, tuple(times), times[-1])) for k in strikes]


def run(name):
    n = PATHS["law" if name.startswith("law-") else name if name in PATHS else "other"]
    rows = []
    for label, model, contract in problems(name):
        p = predicted_gains(model, contract, n_paths=n, seed=stable_seed(ROOT_SEED, name, label))
        rows.append(dict(label=label, ratio=p.ratio, gains=p.gains, standard_errors=p.standard_errors))
    return dict(family=name, methods=METHODS, variance_paths=0 if name in ("law-gbm", *GBM_CASES) else n, rows=rows)


def simulated(name):
    """(gains, jackknife standard errors), one row per problem."""
    if name.startswith("law-"):
        rows = json.loads((RESULTS/"scaling-law-v1"/f"{name}.json").read_text(encoding="utf-8"))["rows"]
        return np.array([r["simulated"] for r in rows]), np.array([r["simulated_error"] for r in rows])
    record = json.loads((RESULTS/"split-v1"/f"variance-{name}.json").read_text(encoding="utf-8"))
    return tuple(np.array(record[k])[:, [1, 3, 4]] for k in ("reduction", "reduction_error"))


def report(folder):
    data = {}
    for name in (*(f"law-{x}" for x in LADDERS), *CASES):
        rows = json.loads((folder/f"{name}.json").read_text(encoding="utf-8"))["rows"]
        data[name] = (rows, np.array([r["gains"] for r in rows]), np.array([r["standard_errors"] for r in rows]), *simulated(name))
    print("Predicted gain, simulated gain and their quotient (standard error in percent)\n")
    print("| family | size or strike | R | "+" | ".join(f"{m}: predicted | simulated | quotient" for m in METHODS)+" |")
    print("|---|"+"---:|"*11)
    quotients = []
    for name, (rows, p, pe, s, se) in data.items():
        q, qe = p/s, p/s*np.hypot(pe/p, se/s)
        quotients += [(name, r["label"], m, *x) for r, *cells in zip(rows, q, qe) for m, *x in zip(METHODS, *cells)]
        for i, r in enumerate(rows):
            print(f"| {name} | {r['label']:.4g} | {r['ratio']:.3g} | "+" | ".join(
                f"{p[i, k]:.3g} ({100*pe[i, k]/p[i, k]:.0f}%) | {s[i, k]:.3g} ({100*se[i, k]/s[i, k]:.0f}%) | {q[i, k]:.2f} ({qe[i, k]:.2f})"
                for k in range(3))+" |")
    for m in METHODS:
        q = np.array([x[3] for x in quotients if x[2] == m])
        print(f"\n{m}: {len(q)} quotients, {np.mean(abs(np.log(q)) < math.log(1.25)):.0%} within a factor 1.25, "
              f"range {q.min():.2f} to {q.max():.2f}, median {np.median(q):.2f}", end="")
    print()

    figure, axes = plt.subplots(1, 3, figsize=(10, 4.1), sharex=True, sharey=True)
    for axis, (name, title) in zip(axes, LADDERS.items()):
        _, p, _, s, _ = data[f"law-{name}"]
        x = [r["total_variance"] for r in json.loads((RESULTS/"scaling-law-v1"/f"law-{name}.json").read_text(encoding="utf-8"))["rows"]]
        for k, method in enumerate(METHODS):
            colour, marker, _ = LINES[method]
            axis.loglog(x, p[:, k], color=colour, lw=2)
            axis.loglog(x, s[:, k], marker, color=colour, ms=7, markeredgecolor="white", markeredgewidth=1.2)
        axis.set_title(title, loc="left", fontsize=9.5, color="#191919")
        axis.set_xlabel("total variance up to maturity")
        axis.minorticks_off()
    axes[0].set_ylabel("times less variance per path")
    figure.suptitle("Lines: predicted, nothing fitted. Points: simulated.", x=.01, ha="left", fontsize=11)
    finish(figure, [handle(m, ls="") for m in METHODS], folder/"law.svg")

    figure, axis = plt.subplots(figsize=(5.6, 5.4))
    axis.loglog([3, 3e9], [3, 3e9], color="#b5b5b5", lw=1)
    for name in CASES:
        _, p, _, s, _ = data[name]
        for k, method in enumerate(METHODS):
            colour, marker, _ = LINES[method]
            axis.loglog(p[:, k], s[:, k], marker, color=colour, ms=7, markeredgecolor="white", markeredgewidth=1.2)
    axis.set(xlabel="predicted gain", ylabel="simulated gain")
    axis.set_title("All 19 contracts", loc="left", fontsize=11)
    axis.minorticks_off()
    finish(figure, [handle(m, ls="") for m in METHODS], folder/"contracts.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("--families", nargs="+", default=[*(f"law-{x}" for x in LADDERS), *CASES])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "report":
        return report(args.output)
    for name in args.families:
        path = args.output/f"{name}.json"
        if not path.exists():
            start = perf_counter()
            write_json(path, dict(**run(name), root_seed=ROOT_SEED, command=recorded_command(), environment=environment_metadata()))
            print(f"{name} {perf_counter()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
