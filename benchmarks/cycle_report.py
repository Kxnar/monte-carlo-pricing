"""Recompute the fixed-cost gamma comparisons from the archived calls."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.cycle_gamma import BOOT_SEED, EVAL_SEED, GRID, METHODS, REPEATS, TARGET_NS, order, sha


def call_stats(case, method, rows, indices):
    """Resample calls as units, preserving covariance between time and error."""
    target = float(case["gamma"])
    paths = int(rows[0]["paths"])
    if any(int(r["paths"]) != paths for r in rows):
        raise ValueError("Evaluation path count changed")
    record = dict(case=int(case["case"]), dates=int(case["dates"]), method=method, paths=paths,
                  failed=sum(bool(r["failure"]) for r in rows), mean_ms=None, median_ms=None,
                  cpu_ms=None, moves_per_path=None, choices_per_path=None, words_per_path=None,
                  variance=None, bias=None, mae=None, rmse=None, adjusted_rmse=None, covered=None,
                  wrong_sign=None, zero_se=None, zeros=None)
    if record["failed"]:
        return record, None

    def column(key):
        return np.array([float(r[key]) for r in rows])

    x, se, wall = column("gamma"), column("se"), column("wall_ns")
    if not (np.isfinite(x).all() and np.isfinite(se).all() and np.isfinite(wall).all()
            and np.all(wall > 0.) and np.all(se >= 0.)):
        raise ValueError("Invalid numerical result")
    error = x - target
    squared = error**2
    record.update(mean_ms=wall.mean()/1e6, median_ms=np.median(wall)/1e6,
                  cpu_ms=column("cpu_ns").mean()/1e6, moves_per_path=column("transitions").mean()/paths,
                  choices_per_path=column("choices").mean()/paths, words_per_path=column("words").mean()/paths,
                  variance=paths*np.mean(se**2), bias=error.mean(), mae=np.abs(error).mean(),
                  rmse=np.sqrt(squared.mean()), adjusted_rmse=np.sqrt(squared.mean()*wall.mean()/TARGET_NS),
                  covered=np.count_nonzero(np.abs(error) <= 1.96*se), wrong_sign=np.count_nonzero(x*target < 0),
                  zero_se=np.count_nonzero(se == 0), zeros=np.count_nonzero(x == 0))
    boot = np.sqrt(squared[indices].mean(axis=1) * wall[indices].mean(axis=1) / TARGET_NS)
    return record, boot


def comparison(grid, dates, ids, base, stats, boot):
    row = dict(grid=grid, dates=dates, baseline=base, cases=len(ids), status="ok", raw_wins=None,
               raw_ratio=None, adjusted_wins=None, adjusted_ratio=None, p025=None, p975=None)
    pairs = [(stats[i, base], stats[i, "integrated"]) for i in ids]
    if any(a["failed"] or b["failed"] for a, b in pairs):
        row["status"] = "incomplete"
        return row
    if any(b["rmse"] == 0 or np.any(boot[i, "integrated"] == 0) for i, (_, b) in zip(ids, pairs)):
        row["status"] = "undefined"
        return row
    for prefix, key in (("raw", "rmse"), ("adjusted", "adjusted_rmse")):
        row[prefix+"_wins"] = sum(b[key] < a[key] for a, b in pairs)
        row[prefix+"_ratio"] = np.median([a[key]/b[key] for a, b in pairs])
    ratios = [boot[i, base] / boot[i, "integrated"] for i in ids]
    row["p025"], row["p975"] = np.quantile(np.median(ratios, axis=0), [.025, .975])
    return row


def summarize(cases, runs):
    if [int(c["case"]) for c in cases] != list(range(len(GRID))):
        raise ValueError("Incomplete case grid")
    rows = {(i, m): [] for i in range(len(cases)) for m in METHODS}
    for r, (i, k, j) in zip(runs, order(), strict=True):
        if (int(r["case"]), r["method"], int(r["rep"]), int(r["seed"])) != (
                i, METHODS[k], j, EVAL_SEED + 1000*i + 100*k + j):
            raise ValueError("Unexpected call order or seed")
        rows[i, METHODS[k]].append(r)
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    stats, boot = {}, {}
    for i, case in enumerate(cases):
        indices = rng.integers(REPEATS, size=(10000, REPEATS))
        for method in METHODS:
            stats[i, method], boot[i, method] = call_stats(case, method, rows[i, method], indices)
    comparisons = []
    for grid in ("original", "extra"):
        group = [i for i, case in enumerate(cases) if case["grid"] == grid]
        for m in [*sorted({int(cases[i]["dates"]) for i in group}), "all"]:
            ids = [i for i in group if m == "all" or int(cases[i]["dates"]) == m]
            for base in ("survival", "cycles"):
                comparisons.append(comparison(grid, m, ids, base, stats, boot))
    return list(stats.values()), comparisons


def report(folder):
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    for name, expected in meta["data_sha256"].items():
        if sha(folder / name) != expected:
            raise ValueError(f"Data digest mismatch for {name}")
    with (folder / "cases.csv").open(encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    with gzip.open(folder / "runs.csv.gz", "rt", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    stats, comparisons = summarize(cases, runs)
    print("Pilot and evaluation failures", meta["pilot_failures"], meta["evaluation_failures"])
    print("Largest forward/backward gamma disagreement",
          max(abs(float(c["gamma"]) - float(c["gamma_backward"])) for c in cases))
    for row in comparisons:
        print(*row.values())
    for method in METHODS:
        sample = [r for r in stats if r["method"] == method]
        if any(r["failed"] for r in sample):
            print(method, "incomplete")
            continue
        print(method, "min, median, max case mean ms", np.quantile([r["mean_ms"] for r in sample], [0, .5, 1]),
              "covered, wrong sign, zero-SE", [sum(r[k] for r in sample) for k in ("covered", "wrong_sign", "zero_se")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
