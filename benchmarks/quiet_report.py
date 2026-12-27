"""Rebuild quiet timing results using the published pass flags, without pricing."""
import argparse
import csv
import json
import lzma
from pathlib import Path

import numpy as np

from quiet_grid import PAIRS, ROOT, V2

FOLDER = ROOT/"results/contract-grid-v2-quiet"
COSTS = ("repeat", "with_setup", "with_setup_fit")
COMPARISONS = (("MC", "Rule"), ("Sobol", "Rule"), ("MC", "split"),
               ("Sobol", "Sobol split"), ("Sobol", "Rotated split"))


def inputs(folder):
    with lzma.open(folder/"timings.json.xz", "rt") as file:
        data = json.load(file)
    with (V2/"contracts.csv").open() as file:
        published = {(r["id"], r["method"]): r for r in csv.DictReader(file)}
    return data, published


def costs(rows):
    repeat, setup, first, fit = np.asarray(rows, dtype=float)[:, ::2].T
    return np.array([repeat, setup+first, setup+first+fit])


def draws(rng):
    # Keep each even trial together with the following reversed trial.
    blocks = rng.integers(0, PAIRS//2, size=(10000, PAIRS//2))
    return (2*blocks[:, :, None]+np.arange(2)).reshape(len(blocks), PAIRS)


def interval(value, boot):
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{value:.3g} [{low:.3g}, {high:.3g}]"


def ratios(data, published, rng, writer):
    writer.writerow(["id", "control", "comparison", "split", "control_status", "split_status",
                     "comparable", "published_repeat",
                     *(k+s for k in COSTS for s in ("", "_lo", "_hi"))])
    groups = {}
    for name, methods in data["cases"].items():
        rule = next(m for m in methods if published[name, m]["rule_choice"] == "True")
        sample = draws(rng)
        times = {m: costs(rows) for m, rows in methods.items()}
        cache = {}
        for control, comparison in COMPARISONS:
            split = rule if comparison == "Rule" else comparison
            statuses = [published[name, m]["status"] for m in (control, split)]
            comparable = statuses == ["pass", "pass"]
            prior = published[name, split][control.lower()+"_ratio"]
            row = [name, control, comparison, split, *statuses, comparable, prior]
            if (control, split) not in cache:
                trials = times[control]/times[split]
                boot = np.array([np.median(t[sample], axis=1) for t in trials])
                cache[control, split] = np.median(trials, axis=1), boot
            estimates, boot = cache[control, split]
            for value, dist in zip(estimates, boot):
                row.extend([value, *np.percentile(dist, [2.5, 97.5])])
            writer.writerow(row)
            if comparable:
                group = groups.setdefault((name[0], control, comparison), {})
                group[name] = estimates, boot
    return groups


def summary(groups):
    print("| Panel | Control | Cost | Faster / comparable | Median [95%] | Minimum [95%] | ID |")
    print("|---|---|---|---:|---:|---:|---|")
    for prefix in "NGT":
        for control in ("MC", "Sobol"):
            cases = groups[prefix, control, "Rule"]
            est, boot = (np.array(a) for a in zip(*cases.values()))
            for k, cost in enumerate(("Repeat", "With setup", "With setup and fit")):
                values = est[:, k]
                dist = boot[:, k]
                mid = interval(np.median(values), np.median(dist, axis=0))
                low = interval(values.min(), dist.min(axis=0))
                print(f"| {prefix} | {control} | {cost} | {sum(values > 1)} / {len(values)} | "
                      f"{mid} | {low} | {list(cases)[values.argmin()]} |")


def revisions(data, rng, writer):
    writer.writerow(["id", "method", "phase", "original_us", "main_us", "main_over_original", "lo", "hi"])
    for name, methods in data["check"].items():
        sample = draws(rng)
        for method, rows in methods.items():
            for k, phase in enumerate(("setup", "repeat")):
                original, main = np.asarray(rows)[:, :, 2*k].T
                trial = main/original
                bounds = np.percentile(np.median(trial[sample], axis=1), [2.5, 97.5])
                writer.writerow([name, method, phase, np.median(original)/1000, np.median(main)/1000,
                                 np.median(trial), *bounds])


def report(folder, output):
    data, published = inputs(folder)
    rng = np.random.default_rng(20261227)
    output.mkdir(exist_ok=True, parents=True)
    with (output/"ratios.csv").open("w", newline="") as file:
        groups = ratios(data, published, rng, csv.writer(file, lineterminator="\n"))
    summary(groups)
    with (output/"revisions.csv").open("w", newline="") as file:
        revisions(data, rng, csv.writer(file, lineterminator="\n"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.folder, args.output)
