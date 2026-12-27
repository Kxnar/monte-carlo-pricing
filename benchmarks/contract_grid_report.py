"""Rebuild the contract grid tables and figure from the compressed individual runs."""
import argparse
import csv
import json
import lzma
from pathlib import Path
import statistics

import numpy as np

from contract_grid import BUDGETS, METHODS, ROOT, rmse

PANELS = {"Grid": "G", "Tight": "T", "Heston": ("A", "B", "C")}
PAIRS = {"MC": ("split", ["MC"]), "Sobol": ("Sobol split", ["Sobol"]),
         "Best vs MC split": ("split", ["MC", "Sobol"])}


def read(path):
    with lzma.open(path, "rt") as file:
        return json.load(file)["cases"]


def passed(case, method):
    rows = case["methods"][method]["holdout"]
    return bool(rows) and rmse(rows, case["reference"]) <= case["target"]


def comparison(case, pair):
    """A missing or failed price never earns a time comparison."""
    split, controls = PAIRS[pair]
    if "excluded" in case or not passed(case, split):
        return None
    runs = case["methods"]
    ratios = []
    for control in controls:
        if passed(case, control):
            pairs = zip(runs[control]["holdout"], runs[split]["holdout"], strict=True)
            ratios.append((statistics.median(a[1]/b[1] for a, b in pairs), control))
    return min(ratios, default=None)


def seconds(rows):
    return sum(row[1] for row in rows)*1e-9


def panels(records):
    for panel, prefix in PANELS.items():
        yield panel, [c for c in records if c["name"].startswith(prefix) and "excluded" not in c]


def table(records):
    print("| Panel | Comparison | Both pass | P10 | Median | P90 | Worst (ratio) | Split slower |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for panel, cases in panels(records):
        for pair in (["MC"] if panel == "Heston" else PAIRS):
            results = [(v[0], c["name"]) for c in cases if (v := comparison(c, pair)) is not None]
            if not results:
                print(f"| {panel} | {pair} | 0/{len(cases)} | — | — | — | — | — |")
                continue
            worst, name = min(results)
            low, mid, high = np.percentile([r for r, _ in results], [10, 50, 90])
            print(f"| {panel} | {pair} | {len(results)}/{len(cases)} | {low:.3g} | {mid:.3g} | "
                  f"{high:.3g} | {name} ({worst:.3g}) | {sum(r < 1 for r, _ in results)} |")

    print("\n| Panel | Method | No budget | Holdout misses | Fitting (s) | Budget search (s) |")
    print("|---|---|---:|---:|---:|---:|")
    for panel, cases in panels(records):
        for method in (METHODS[:2] if panel == "Heston" else METHODS):
            runs = [c["methods"][method] for c in cases]
            attempts = sum(bool(r["holdout"]) for r in runs)
            missed = attempts - sum(passed(c, method) for c in cases)
            fit = sum(seconds(r["fits"]) for r in runs)
            search = sum(seconds(rows) for r in runs for rows in r["pilots"])
            print(f"| {panel} | {method} | {len(cases)-attempts} | {missed}/{attempts} | {fit:.3f} | {search:.3f} |")


def details(records, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["id", "strike", "volatility", "years", "fixings", "rate", "target", "reference",
                      "refinement", "method", "paths", "slope", "pilot_rmse", "holdout_rmse", "status",
                      "median_ms", "fit_s", "search_s", "MC_ratio", "Sobol_ratio", "best_ratio", "best_control"])
        for c in records:
            put, model = c["put"], c["model"]
            contract = [c["name"], put["strike"], model.get("volatility"), put["maturity"],
                        len(put["fixing_times"]), model["rate"], c["target"]]
            if "excluded" in c:
                out.writerow(contract + [""]*7 + [c["excluded"]] + [""]*7)
                continue
            for method, r in c["methods"].items():
                held = r["holdout"]
                status = "pass" if passed(c, method) else "miss" if held else "exhausted"
                ratios = [None]*4
                if method == "split":
                    mc, best = comparison(c, "MC"), comparison(c, "Best vs MC split") if "Sobol" in c["methods"] else None
                    ratios = [mc and mc[0], None, best and best[0], best and best[1]]
                if method == "Sobol split":
                    sobol = comparison(c, "Sobol")
                    ratios[1] = sobol and sobol[0]
                out.writerow(contract + [c["reference"], c["change"], method, BUDGETS[len(r["pilots"])-1],
                             r["fits"][-1][0] if r["fits"] else None, rmse(r["pilots"][-1], c["reference"]),
                             rmse(held, c["reference"]) if held else None, status,
                             statistics.median(row[1] for row in held)*1e-6 if held else None,
                             seconds(r["fits"]), sum(map(seconds, r["pilots"])), *ratios])


def figure(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    grid = [c for c in records if c["name"].startswith("G")]
    palette = LinearSegmentedColormap.from_list("ratio", ["#ab4019", "#fffaf2", "#00686c"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 7.3), sharey=True)
    fig.subplots_adjust(left=.13, right=.99, bottom=.14, top=.79, wspace=.09)
    fig.text(.02, .94, "Control time divided by smoothed split time", weight="bold", fontsize=18)
    fig.text(.02, .89, "Black-Scholes   /   Target RMSE 0.005   /   Each column gives years and fixing count",
             fontsize=12, color="#344454")
    for ax, pair, label in zip(axes, ["MC", "Best vs MC split", "Sobol"],
                               ["Both MC", "Best control vs MC split", "Both Sobol"]):
        ax.set_title(label, fontsize=12, weight="bold", pad=12)
        ax.set_xlim(0, 4)
        ax.set_ylim(12, 0)
        ax.set_xticks(np.arange(4)+.5, ["½ y · 2", "½ y · 12", "2 y · 2", "2 y · 12"])
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(12)+.5, [f"K {k}    {s}%" for k in (60, 85, 100, 120) for s in (20, 45, 80)])
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        for i, case in enumerate(grid):
            y, x = divmod(i, 4)
            result = comparison(case, pair)
            if result is None:
                color, text, ink = "#e7eaed", "—", "#677380"
            else:
                ratio = result[0]
                z = np.clip(np.log10(ratio)/1.5, -1, 1)
                color = palette((z+1)/2)
                text = f"{ratio:.0f}" if ratio >= 100 else f"{ratio:.3g}"
                ink = "white" if abs(z) > .68 else "#1c222a"
            ax.add_patch(plt.Rectangle((x, y), 1, 1, facecolor=color, ec="white", lw=1.5))
            ax.text(x+.5, y+.5, text, ha="center", va="center", fontsize=10, color=ink)
        for y in (3, 6, 9):
            ax.axhline(y, color="white", lw=4)
    fig.text(.02, .815, "Strike    Vol.", fontsize=10, weight="bold")
    fig.text(.02, .065, "Below 1   split slower", color="#a33d16", fontsize=12, weight="bold")
    fig.text(.27, .065, "Above 1   split faster", color="#00686c", fontsize=12, weight="bold")
    fig.text(.51, .065, "—   No passing pair on held-out trials", fontsize=12, color="#495865")
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"results/contract-grid-v1/runs.json.xz")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--figure", type=Path)
    options = parser.parse_args()
    records = read(options.input)
    table(records)
    if options.csv:
        details(records, options.csv)
    if options.figure:
        figure(records, options.figure)
