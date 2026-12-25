"""Figures for the split estimator and the timed experiment.

    python benchmarks/split_figures.py --split results/split-v1 --frontier results/frontier-v1

DIR/law.svg        gains of the three estimators against sigma^2 T, predicted and simulated
DIR/variance.svg   variance per path against plain Monte Carlo, every case and strike
DIR/coverage.svg   how often a 95% interval holds, against the expected number of paths in the band
DIR/frontier.svg   error against seconds, set-up included. The three-control and unsmoothed
                   split estimators are left out for legibility; `frontier.py table` prints them.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_figures import finish, plt                                   # also sets the common style
from matplotlib.lines import Line2D
from frontier import PROBLEMS, summarise
from split_study import CASES, METHODS

LINES = {"plain": ("#666666", "o", "plain Monte Carlo"), "geometric": ("#257de0", "s", "geometric control"),
         "split": ("#f47230", "D", "split"), "smooth": ("#00b894", "^", "split, smoothed"),
         "rqmc": ("#f47230", "D", "smoothed, Sobol' points"),
         "recursion": ("#6a4ce2", "v", "deterministic recursion")}
TITLES = {"monthly-K100": "GBM, monthly, K = 100", "stress-52": "GBM, 52 fixings, K = 100",
          "B-100": "Heston B, K = 100", "B-80": "Heston B, K = 80",
          "C-100": "Heston C, K = 100", "C-80": "Heston C, K = 80"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def handle(method, **options):
    colour, marker, name = LINES[method]
    return Line2D([], [], color=colour, marker=marker, lw=2, ms=6, label=name, **options)


def law(folder):
    data = load(folder/"law-gbm.json")
    x = np.array([r["volatility"]**2 for r in data["rows"]])*data["contract"]["maturity"]
    figure, axis = plt.subplots(figsize=(6.6, 4.2))
    for i, (method, power) in enumerate(zip(data["methods"], ("-1", "-3/2", "-2"))):
        colour, marker, name = LINES[method]
        predicted, simulated = ([r[k][i] for r in data["rows"]] for k in ("predicted", "simulated"))
        axis.loglog(x, predicted, color=colour, lw=2)
        axis.loglog(x, simulated, marker, color=colour, ms=7, markeredgecolor="white", markeredgewidth=1.2)
        axis.annotate(f"{name}, power {power}", (x[1], simulated[1]), (9, 6), textcoords="offset points",
                      fontsize=8.5, color="#191919")
    axis.set_title("Variance reduction against plain Monte Carlo, at the money, GBM", loc="left", fontsize=10)
    axis.minorticks_off()
    axis.set_xlabel("volatility² × maturity")
    axis.set_ylabel("times less variance per path")
    finish(figure, [Line2D([], [], color="#666666", lw=2, label="predicted, nothing fitted"),
                    Line2D([], [], color="#666666", marker="o", ls="", label="simulated")], folder/"law.svg")


def variance(folder):
    rows = []
    for case in CASES:
        data = load(folder/f"variance-{case}.json")
        name = f"Heston {case}" if len(case) == 1 else "GBM "+case.split("-K")[0]
        rows += [(f"{name}, K = {k:.0f}", dict(zip(METHODS, r))) for k, r in zip(data["strikes"], data["reduction"])]
    y = np.arange(len(rows))[::-1]
    figure, axis = plt.subplots(figsize=(8, 6.4))
    for method in ("geometric", "split", "smooth"):
        axis.semilogx([r[method] for _, r in rows], y, LINES[method][1], color=LINES[method][0], ms=7,
                      markeredgecolor="white", markeredgewidth=1.2)
    axis.set_yticks(y, [name for name, _ in rows])
    axis.grid(axis="y", visible=False)
    axis.minorticks_off()
    axis.set_title("How many times less variance per path than plain Monte Carlo", loc="left", fontsize=10)
    axis.set_xlabel("variance reduction (cost per path not included)")
    finish(figure, [handle(m, ls="") for m in ("geometric", "split", "smooth")], folder/"variance.svg")


def coverage(folder):
    hits, rates = [], []
    for case in CASES:
        band, data = load(folder/f"band-{case}.json"), load(folder/f"coverage-{case}.json")
        for share, (split, smooth) in zip(band["share"], data["coverage"]):
            hits += [share*n for n in data["sample_sizes"]]
            rates += [(100*a, 100*b) for a, b in zip(split, smooth)]
    figure, axis = plt.subplots(figsize=(6.6, 4))
    axis.axhline(95, color="#666666", lw=1, ls="--")
    for method, values in zip(("split", "smooth"), np.array(rates).T):
        colour, marker, _ = LINES[method]
        axis.semilogx(hits, values, marker, color=colour, ms=7, markeredgecolor="white", markeredgewidth=1)
    axis.minorticks_off()
    axis.set_ylim(0, 102)
    axis.set_title("How often a nominal 95% interval contains the price", loc="left", fontsize=10)
    axis.set_xlabel("expected number of simulated paths in the band G < K < A")
    axis.set_ylabel("coverage, % of 1,000 repeats")
    finish(figure, [handle(m, ls="") for m in ("split", "smooth")], folder/"coverage.svg")


def frontier(folder):
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
    shown = ("plain", "geometric", "smooth", "rqmc", "recursion")
    for axis, name in zip(axes.flat, PROBLEMS):
        rows = summarise(load(folder/f"frontier-{name}.json"))
        for method in shown:
            part = [r for r in rows if r["method"] == method]
            colour, marker, _ = LINES[method]
            axis.loglog([r["seconds"] for r in part], [max(r["rmse"], 1e-14) for r in part], color=colour,
                        marker=marker, lw=2, ms=5)
            axis.fill_between([r["seconds"] for r in part], [max(r["rmse_low"], 1e-14) for r in part],
                              [max(r["rmse_high"], 1e-14) for r in part], color=colour, alpha=.12, lw=0)
        axis.set_title(TITLES[name], fontsize=9.5, loc="left", color="#191919")
        axis.minorticks_off()
    for axis in axes[1]:
        axis.set_xlabel("seconds, set-up included")
    for axis in axes[:, 0]:
        axis.set_ylabel("root-mean-square error")
    figure.suptitle("Error against time on one thread", x=.01, ha="left", fontsize=11)
    finish(figure, [handle(m) for m in shown], folder/"frontier.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", type=Path)
    parser.add_argument("--frontier", type=Path)
    args = parser.parse_args()
    if args.split:
        law(args.split)
        variance(args.split)
        coverage(args.split)
    if args.frontier:
        frontier(args.frontier)


if __name__ == "__main__":
    main()
