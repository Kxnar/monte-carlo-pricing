"""An unpaired challenge to first-move integration, with fresh survival paths."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np

from benchmarks import first_shock as study
from mcpricing.barrier import _discount, _final_step_values, _inv_mills_and_log_sf, _steps
from mcpricing.qmc import norm_ppf


def observations(model, put, n, seed):
    """Differentiate one-step survival twice. See docs/BARRIER_SURVIVAL.md."""
    rng = np.random.Generator(np.random.PCG64(seed))
    x = np.full(n, math.log(model.spot))
    dx = np.full(n, 1. / model.spot)
    d2x = -dx**2
    log_w, dw, d2w = np.zeros((3, n))
    _, drift, sd = _steps(model, put)
    for mu, s in zip(drift[:-1], sd[:-1]):
        a = (math.log(put.barrier) - x - mu) / s
        mills, log_sf, sf = _inv_mills_and_log_sf(a)
        u = np.clip(rng.random(n), 2.**-53, 1. - 2.**-53)
        z = -norm_ppf(np.maximum(u * sf, 1e-300))
        # c = dz/da. Match the existing estimator's far-tail convention.
        log_c = np.log(u) + .5 * (z-a) * (z+a)
        c = np.where(mills > 0., np.exp(np.minimum(log_c, 0.)), 0.)
        log_w += log_sf
        dw += mills * dx / s
        d2w += mills * (d2x / s - (mills-a) * (dx/s)**2)
        x += mu + s*z
        d2x = (1.-c)*d2x + c*(z*c-a)*dx**2/s
        dx *= 1.-c

    h, hx, hxx_minus_hx, _, _ = _final_step_values(model, put, x)
    delta = hx*dx + h*dw
    gamma = (hxx_minus_hx + hx)*dx**2 + hx*(d2x + 2*dx*dw) + h*(d2w + dw**2)
    return np.asarray([h, delta, gamma]) * (_discount(model, put) * np.exp(log_w))


def repetition(i, j):
    seed = 1030000 + 64*i + j
    values = observations(*study.contract(i), study.N, seed)
    if not np.all(np.isfinite(values)):
        raise ArithmeticError(f"Nonfinite values at case {i}, repetition {j}")
    row = dict(case=i, rep=j, seed=seed)
    for name, x in zip(study.OUTPUTS, values):
        row[name] = x.mean()
        row[name+"_var"] = x.var(ddof=1)
    return row


def summarize(cases, runs):
    rows = []
    for case in cases:
        sample = [r for r in runs if r["case"] == case["case"]]
        if [r["rep"] for r in sample] != list(range(study.REPEATS)):
            raise ValueError("Missing survival repetitions")
        for name in study.OUTPUTS:
            var = np.array([r[name+"_var"] for r in sample])
            x = np.array([r[name] for r in sample])
            error = x - case[name]
            rows.append(dict(case=int(case["case"]), quantity=name, variance=var.mean(),
                             mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error**2)),
                             covered=np.count_nonzero(abs(error) <= 1.96*np.sqrt(var/study.N)),
                             zero_var=np.count_nonzero(var == 0), wrong_sign=np.count_nonzero(x*case[name] < 0),
                             zero=np.count_nonzero(x == 0)))
    return rows


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    baseline = study.ROOT / "results/first-shock-v1"
    cases, paired = study.read_data(baseline)
    runs = []
    for i in range(len(study.GRID)):
        print(f"Case {i}: {study.GRID[i]}", flush=True)
        runs.extend(repetition(i, j) for j in range(study.REPEATS))
    summary = summarize(cases, runs)
    files = {"runs.csv.gz": gzip.compress(study.csv_data(runs), mtime=0),
             "summary.csv": study.csv_data(summary)}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    sources = ("benchmarks/barrier_survival.py", "benchmarks/first_shock.py", "mcpricing/barrier.py",
               "mcpricing/qmc.py", "mcpricing/gbm.py", "docs/BARRIER_SURVIVAL.md",
               "results/first-shock-v1/metadata.json", "results/first-shock-v1/cases.csv",
               "results/first-shock-v1/runs.csv.gz")
    metadata = dict(
        python=platform.python_version(), numpy=np.__version__, paths=study.N, repeats=study.REPEATS,
        generator="PCG64", seed="1030000 + 64*case + rep", grid="../first-shock-v1/cases.csv",
        sha256={src: hashlib.sha256((study.ROOT / src).read_bytes()).hexdigest() for src in sources},
        data_sha256={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    base = study.summarize(cases, paired)
    for m in sorted({dates for _, _, dates in study.GRID}):
        group = [(a, b) for a, b in zip(base, summary, strict=True)
                 if b["quantity"] == "gamma" and study.GRID[b["case"]][2] == m]
        wins = sum(a["conditional_rmse"] < b["rmse"] for a, b in group)
        print(m, "dates, lower gamma RMSE with first move", wins, "/", len(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new folder for the follow-up")
    run(parser.parse_args().output)
