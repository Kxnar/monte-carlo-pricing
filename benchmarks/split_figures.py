"""Figures for the split estimator and the timed experiment.

    python benchmarks/split_figures.py --law results/scaling-law-v1 --split results/split-v1 --frontier results/frontier-v1

DIR/law.png        gains of the three estimators against the total variance, predicted and simulated
DIR/variance.png   variance per path against plain Monte Carlo, every case and strike
DIR/coverage.png   how often a 95% interval holds, against the expected number of paths in the band
DIR/frontier.png   error against seconds, set-up included. The three-control and unsmoothed
                   split estimators are left out for legibility; `frontier.py table` prints them.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from study_records import load_record as load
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


plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#e7e7e7", "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": .6, "svg.hashsalt": "heston"})


def finish(figure, handles, path):
    figure.legend(handles=handles, loc="lower center", ncols=len(handles), frameon=False, labelcolor="#666666")
    figure.tight_layout(rect=(0, .05, 1, .98))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def handle(method, **options):
    colour, marker, name = LINES[method]
    return Line2D([], [], color=colour, marker=marker, lw=2, ms=6, label=name, **options)


def law(folder):
    figure, axes = plt.subplots(1, 3, figsize=(10, 4.1), sharex=True, sharey=True)
    titles = ("Black-Scholes, volatility 5% to 80%", "Heston B, variance × 1/256 to 4", "Heston C, variance × 1/256 to 4")
    for axis, name, title in zip(axes, ("gbm", "B", "C"), titles):
        data = load(folder/f"law-{name}.json")
        x = np.array([r["total_variance"] for r in data["rows"]])
        for i, (method, power) in enumerate(zip(data["methods"], (-1, -1.5, -2))):
            colour, marker, _ = LINES[method]
            gain, error = (np.array([r[k][i] for r in data["rows"]]) for k in ("simulated", "simulated_error"))
            if name == "gbm":
                axis.loglog(x, [r["predicted"][i] for r in data["rows"]], color=colour, lw=2)
            else:                                                        # the power through the three smallest sizes
                constant = np.average(np.log(gain[:3]/x[:3]**power), weights=(gain[:3]/error[:3])**2)
                axis.loglog(x, np.exp(constant)*x**power, color=colour, lw=1.5, ls="--")
            axis.loglog(x, gain, marker, color=colour, ms=7, markeredgecolor="white", markeredgewidth=1.2)
        axis.set_title(title, loc="left", fontsize=9.5, color="#191919")
        axis.set_xlabel("total variance up to maturity")
        axis.minorticks_off()
    axes[0].set_ylabel("times less variance per path")
    finish(figure, [handle(m, ls="") for m in ("geometric", "split", "smooth")]
           + [Line2D([], [], color="#666666", lw=2, label="predicted, nothing fitted"),
              Line2D([], [], color="#666666", lw=1.5, ls="--", label="powers -1, -3/2, -2")], folder/"law.png")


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
    finish(figure, [handle(m, ls="") for m in ("geometric", "split", "smooth")], folder/"variance.png")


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
    finish(figure, [handle(m, ls="") for m in ("split", "smooth")], folder/"coverage.png")


def frontier(folder):
    figure, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True)
    shown = ("plain", "geometric", "smooth", "rqmc", "recursion")
    for axis, name in zip(axes.flat, PROBLEMS):
        rows = summarise(load(folder/f"frontier-{name}.json"))
        for method in shown:
            part = [r for r in rows if r["method"] == method]
            if not part:  # All settings may have failed the recursion diagnostics.
                continue
            colour, marker, _ = LINES[method]
            if part[0]["rmse"] < 2e-9:                                   # below the axis from its first setting
                axis.plot(part[0]["seconds"], 1e-9, marker=marker, color=colour, ms=7, clip_on=False, zorder=5)
                axis.annotate(f"error {part[0]['rmse']:.0e} after {1000*part[0]['seconds']:.2g} ms",
                              (part[0]["seconds"], 1e-9), xytext=(7, 5), textcoords="offset points", fontsize=8,
                              color="#666666")
                continue
            axis.loglog([r["seconds"] for r in part], [max(r["rmse"], 1e-14) for r in part], color=colour,
                        marker=marker, lw=2, ms=5)
            axis.fill_between([r["seconds"] for r in part], [max(r["rmse_low"], 1e-14) for r in part],
                              [max(r["rmse_high"], 1e-14) for r in part], color=colour, alpha=.12, lw=0)
        axis.set_title(TITLES[name], fontsize=9.5, loc="left", color="#191919")
        axis.minorticks_off()
        axis.set_ylim(1e-9, 100)
    for axis in axes[1]:
        axis.set_xlabel("seconds, set-up included")
    for axis in axes[:, 0]:
        axis.set_ylabel("root-mean-square error")
    figure.suptitle("Error against time on one thread", x=.01, ha="left", fontsize=11)
    finish(figure, [handle(m) for m in shown], folder/"frontier.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--law", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--frontier", type=Path)
    args = parser.parse_args()
    if args.law:
        law(args.law)
    if args.split:
        variance(args.split)
        coverage(args.split)
    if args.frontier:
        frontier(args.frontier)


if __name__ == "__main__":
    main()
