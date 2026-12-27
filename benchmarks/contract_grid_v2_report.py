"""Rebuild the v2 comparison, per-contract CSV and primary test figure."""
import argparse
import csv
import json
import lzma
import math
from pathlib import Path
from statistics import median

import numpy as np

from contract_grid_report import passed, read, seconds
from contract_grid_v2 import BUDGETS, METHODS, ROOT, rmse

FOLDER = ROOT/"results/contract-grid-v2"
PANELS = (("New", "N"), ("Seen", "G"), ("Tight", "T"))
PAIRS = (("MC", "Rule"), ("Sobol", "Rule"), ("MC", "split"),
         ("Sobol", "Sobol split"), ("Sobol", "Rotated split"))


def panel(records, prefix):
    return [c for c in records if c["name"].startswith(prefix) and "excluded" not in c]


def ratio(case, control, split):
    if split == "Rule":
        split = case["rule"]
    if not passed(case, control) or not passed(case, split):
        return None
    runs = case["methods"]
    return median(a[1]/b[1] for a, b in zip(runs[control]["holdout"], runs[split]["holdout"], strict=True))


def tables(records):
    print("| Panel | Control | Split | Both pass | P10 | Median | P90 | Worst | Split slower |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for label, prefix in PANELS:
        cases = panel(records, prefix)
        for control, split in PAIRS:
            pairs = [(r, c["name"]) for c in cases if (r := ratio(c, control, split)) is not None]
            row = f"| {label} | {control} | {split} | {len(pairs)}/{len(cases)} |"
            if not pairs:
                print(row, "— | — | — | — | — |")
                continue
            worst, name = min(pairs)
            lo, mid, hi = np.percentile([r for r, _ in pairs], [10, 50, 90])
            print(row, f"{lo:.3g} | {mid:.3g} | {hi:.3g} | {name} ({worst:.3g}) | {sum(r < 1 for r, _ in pairs)} |")

    print("\n| Panel | Rule used rotation | All three passed | Rule beat both | Rule missed |")
    print("|---|---:|---:|---:|---:|")
    for label, prefix in PANELS:
        cases = panel(records, prefix)
        both = [min(a, b) for c in cases if (a := ratio(c, "MC", "Rule")) and (b := ratio(c, "Sobol", "Rule"))]
        rotated = sum(c["rule"] == "Rotated split" for c in cases)
        misses = sum(not passed(c, c["rule"]) for c in cases)
        print(f"| {label} | {rotated}/{len(cases)} | {len(both)} | {sum(r > 1 for r in both)} | {misses} |")

    print("\n| Panel | Method | Exhausted | Holdout misses | Setup (s) | Fit (s) | Search (s) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for label, prefix in PANELS:
        cases = panel(records, prefix)
        for method in METHODS:
            runs = [c["methods"][method] for c in cases]
            attempts = sum(bool(r["holdout"]) for r in runs)
            missed = attempts-sum(passed(c, method) for c in cases)
            setup = sum(r["setup"][0] for r in runs)*1e-9
            fit = sum(seconds(r["fits"]) for r in runs)
            search = sum(seconds(rows) for r in runs for rows in r["pilots"])
            print(f"| {label} | {method} | {len(runs)-attempts} | {missed}/{attempts} | "
                  f"{setup:.4f} | {fit:.3f} | {search:.3f} |")


def profile_table(rows):
    print("| Method | 16 paths | 64 | 256 | 1,024 |")
    print("|---|---:|---:|---:|---:|")
    for method in METHODS:
        values = []
        for n in (16, 64, 256, 1024):
            speed = [median(a[1]/b[1] for a, b in r["pairs"]) for r in rows
                     if r["method"] == method and r["paths"] == n]
            values.append(f"{median(speed):.2f}")
        print(f"| {method} |", " | ".join(values), "|")


def details(records, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["id", "strike", "vol", "years", "fixings", "rate", "target", "reference", "refinement",
                      "method", "rule_choice", "paths", "slope", "pilot_rmse", "holdout_rmse", "status",
                      "median_ms", "setup_s", "fit_s", "search_s", "mc_ratio", "sobol_ratio"])
        for c in records:
            put, model = c["put"], c["model"]
            contract = [c["name"], put["strike"], model["volatility"], put["maturity"],
                        len(put["fixing_times"]), model["rate"], c["target"]]
            if "excluded" in c:
                out.writerow(contract + [""]*8 + [c["excluded"]] + [""]*6)
                continue
            for method, r in c["methods"].items():
                held = r["holdout"]
                status = "pass" if passed(c, method) else "miss" if held else "exhausted"
                ratios = [ratio(c, m, method) for m in ("MC", "Sobol")] if method.endswith("split") else [None]*2
                out.writerow(contract + [c["reference"], c["change"], method, method == c["rule"],
                             BUDGETS[len(r["pilots"])-1], r["fits"][-1][0] if r["fits"] else None,
                             rmse(r["pilots"][-1], c["reference"]), rmse(held, c["reference"]) if held else None,
                             status, median(row[1] for row in held)*1e-6 if held else None,
                             r["setup"][0]*1e-9, seconds(r["fits"]), sum(map(seconds, r["pilots"])), *ratios])


def figure(records, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def h(c):
        return c["model"]["volatility"]*math.sqrt(c["put"]["maturity"])

    cases = sorted(panel(records, "N"), key=h)
    fig, axes = plt.subplots(1, 2, figsize=(10, 9.4), sharey=True)
    fig.subplots_adjust(left=.25, right=.97, top=.84, bottom=.105, wspace=.14)
    fig.text(.035, .944, "Control time divided by split time", fontsize=19, weight="bold")
    fig.text(.035, .903, "24 new puts    /    Target RMSE 0.005    /    Rotated Sobol split when σ√T ≥ 0.8",
             color="#394e61", fontsize=12)
    x = [math.log2(v) for c in cases for m in ("MC", "Sobol") if (v := ratio(c, m, "Rule"))]
    low, high = min([0., *x])-.25, max([1., *x])+1.5
    for ax, control in zip(axes, ("MC", "Sobol")):
        values = [ratio(c, control, "Rule") for c in cases]
        ax.set_xlim(low, high)
        ax.set_ylim(len(cases)-.5, -.5)
        ax.set_title(control+" control", fontsize=12, weight="bold", pad=12)
        ax.spines[:].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(length=0, pad=9)
        ax.axvline(0, color="#607483", lw=1)
        for i, (c, v) in enumerate(zip(cases, values)):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#f2f5f7", zorder=-1)
            if not v:
                failed = [m for m in (control, c["rule"]) if not passed(c, m)]
                label = "Both missed" if len(failed) == 2 else "Control missed" if control in failed else "Split missed"
                ax.text(.15, i, label, va="center", fontsize=10, color="#596571")
                continue
            color = "#00766e" if v > 1 else "#b84516"
            ax.barh(i, math.log2(v), height=.48, color=color)
            ax.text(max(0, math.log2(v))+.12, i, f"{v:.3g}", ha="left", va="center", fontsize=10, color=color)
    axes[0].set_yticks(range(len(cases)), [
        f'{c["name"]}   {h(c):.3f}   {"Rotated" if c["rule"] == "Rotated split" else "     MC"}'
        for c in cases], family="monospace", fontsize=10)
    fig.text(.037, .851, "Put     σ√T      Split", family="monospace", fontsize=10, weight="bold")
    fig.text(.035, .052, "Above 1   split faster", color="#00766e", fontsize=11, weight="bold")
    fig.text(.34, .052, "Both panels use the same log scale. A miss leaves no time ratio.",
             color="#394e61", fontsize=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    records = read(args.folder/"runs.json.xz")
    tables(records)
    print()
    with lzma.open(args.folder/"compare.json.xz", "rt") as file:
        profile_table(json.load(file))
    if args.csv:
        details(records, args.csv)
    if args.figure:
        figure(records, args.figure)
