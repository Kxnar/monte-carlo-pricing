"""Figures for the Heston study, strike 100, one panel per case.

    python benchmarks/heston_figures.py --results DIR

variance.svg  pilot variance of the level corrections; the slope is minus beta.
cost.svg      seconds predicted from the measured time per path against the target error,
              single level (solid) and multilevel (dashed). Markers: the plan was run, filled if
              the achieved error met the target up to sampling noise; no marker: not run.
Reads pilot-*.json and summary.csv in DIR.
"""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

COLOURS = {"euler": "#257de0", "qe": "#f47230", "exact": "#00b894"}
NAMES = {"euler": "Euler", "qe": "QE", "exact": "exact variance"}
MARKERS = {"euler": "o", "qe": "s", "exact": "^"}
CONTROLS = {"none": "no control", "all": "three controls"}
CASES = {"A": "A, mild", "B": "B, equity-like", "C": "C, hard", "D": "D, ten years"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#e7e7e7", "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "grid.linewidth": .6, "svg.hashsalt": "heston"})


def panels(title, ylabel, xlabel):
    figure, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey="row")
    figure.suptitle(title, x=.01, ha="left", fontsize=11)
    for row, control in enumerate(CONTROLS):
        axes[row, 0].set_ylabel(f"{CONTROLS[control]}\n{ylabel}")
        for column, case in enumerate(CASES):
            axes[1, column].set_xlabel(xlabel)
            if not row:
                axes[0, column].set_title(CASES[case], fontsize=9.5, loc="left", color="#191919")
    return figure, axes


def finish(figure, handles, path):
    figure.legend(handles=handles, loc="lower center", ncols=len(handles), frameon=False, labelcolor="#666666")
    figure.tight_layout(rect=(0, .05, 1, .98))
    figure.savefig(path, metadata={"Date": None})
    plt.close(figure)


def scheme_handles():
    return [Line2D([], [], color=c, marker=MARKERS[s], lw=2, label=NAMES[s]) for s, c in COLOURS.items()]


def variance_figure(folder):
    figure, axes = panels("Variance of the correction between neighbouring grids, strike 100",
                          "variance", "steps per month, finer grid")
    for column, case in enumerate(CASES):
        for scheme, colour in COLOURS.items():
            pilot = json.loads((folder/f"pilot-{case}-{scheme}.json").read_text(encoding="utf-8"))
            for row, control in enumerate(CONTROLS):
                output = pilot["outputs"].index([control, 100.0])
                values = [s["variance"][output] for s in pilot["statistics"][1:]]
                axes[row, column].loglog(2**np.arange(1, 6), values, color=colour, marker=MARKERS[scheme], lw=2, ms=5)
    for axis in axes.flat:
        axis.set_xticks(2**np.arange(1, 6), 2**np.arange(1, 6))
        axis.minorticks_off()
    finish(figure, scheme_handles(), folder/"variance.svg")


def cost_figure(folder):
    with (folder/"summary.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if float(r["strike"]) == 100 and r["seconds"]]
    figure, axes = panels("Predicted time for a target error, strike 100, pilot not included",
                          "seconds", "target root-mean-square error")
    for column, case in enumerate(CASES):
        for row, control in enumerate(CONTROLS):
            axis = axes[row, column]
            for scheme, colour in COLOURS.items():
                for levels, style in (("single", "-"), ("multi", "--")):
                    # A plan that could not certify its bias is not a time to the target error.
                    chosen = sorted((r for r in rows if (r["case"], r["controls"], r["scheme"], r["levels"])
                                     == (case, control, scheme, levels) and r["bias_target_met"] == "True"),
                                    key=lambda r: float(r["target"]))
                    axis.loglog([float(r["target"]) for r in chosen], [float(r["seconds"]) for r in chosen],
                                style, color=colour, lw=2)
                    for r in chosen:
                        if r["runs"] != "0":
                            axis.plot(float(r["target"]), float(r["seconds"]), marker=MARKERS[scheme], ms=5, color=colour,
                                      markerfacecolor="white" if r["missed_beyond_noise"] == "True" else colour)
    axes[0, 0].invert_xaxis()
    for axis in axes.flat:
        axis.set_xticks([.05, .01, .002], ["0.05", "0.01", "0.002"])
        axis.minorticks_off()
    finish(figure, scheme_handles()+[Line2D([], [], color="#666666", ls=s, lw=2, label=n)
                                     for s, n in (("-", "single level"), ("--", "multilevel"))]
           + [Line2D([], [], color="#666666", marker="o", ls="", markerfacecolor="white", label="missed, beyond noise")],
           folder/"cost.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    folder = parser.parse_args().results
    variance_figure(folder)
    cost_figure(folder)


if __name__ == "__main__":
    main()
