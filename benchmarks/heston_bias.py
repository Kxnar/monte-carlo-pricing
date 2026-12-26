"""Moments of Heston averages, payoffs and controls at six step sizes on common paths.

    python benchmarks/heston_bias.py --schemes exact euler --cases A B C D --output DIR

One observation is one path, simulated at 1, 2, 4, 8, 16 and 32 steps per fixing
interval from the same randomness. For each step size it gives the vector
(A, G, arithmetic puts, geometric puts), discounted payoffs, one put per strike.
Only the mean and covariance of the joint vector are stored. Every controlled
payoff P - b (G - g*) is linear in it, so its bias, the common-path difference
between two step sizes and all standard errors follow later, for any b and any
reference. No reference price enters the run.

Coefficients must come from the pilot moments, which use a separate stream.
The file is rewritten after each chunk, so an interrupted run resumes: chunk i
always uses the same seed. Euler and QE share seeds, hence Brownian paths.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_reference import CASES
from mcpricing.asian import _Moments
from mcpricing.gbm import AsianPut
from mcpricing.heston import heston_geometric_put, log_geometric_transform
from mcpricing.heston_paths import SCHEMES, simulate_averages
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261226
STEPS = (32, 16, 8, 4, 2, 1)
BLOCK, CHUNK = 4096, 2**17
CHUNKS = dict(A=128, B=128, C=128, D=32)      # 2^24 paths; 2^22 for the ten-year case
FIRST_PASS = 16                               # every file reaches 1/16 before any is completed


def exact_means(case):
    """E[A], E[G] and the geometric puts in continuous time."""
    model, times, strikes = CASES[case][:3]
    return dict(A=model.spot*float(np.mean(np.exp((model.rate-model.dividend)*np.array(times)))),
                G=model.spot*float(log_geometric_transform(model, times, [1.])[0].real),
                puts=[heston_geometric_put(model, AsianPut(k, times, times[-1])).price for k in strikes])


def observations(case, scheme, rng, n_paths, steps=STEPS):
    """Shape (n_paths, len(steps) * (2 + 2 * strikes)): one block of columns per step size."""
    model, times, strikes = CASES[case][:3]
    discount, strikes = math.exp(-model.rate*times[-1]), np.array(strikes)
    columns = []
    for a, g in zip(*simulate_averages(model, times, steps, n_paths, rng, scheme)):
        columns += [a[:, None], g[:, None], discount*np.maximum(strikes-a[:, None], 0),
                    discount*np.maximum(strikes-g[:, None], 0)]
    return np.concatenate(columns, axis=1)


def add_chunk(moments, case, scheme, split, index):
    stream = "exact" if scheme == "exact" else "normals"
    rng = np.random.default_rng(stable_seed(ROOT_SEED, "bias", case, stream, split, index))
    for _ in range(CHUNK//BLOCK):
        moments.update(observations(case, scheme, rng, BLOCK))


def pack(moments):
    return dict(paths=moments.n, mean=moments.mean, covariance=moments.covariance)


def unpack(record):
    moments = _Moments(len(record["mean"]))
    moments.n, moments.mean = record["paths"], np.array(record["mean"])
    moments.m2 = np.array(record["covariance"])*(moments.n-1)
    return moments


def source_hash():
    root = Path(__file__).resolve().parents[1]
    files = ("mcpricing/heston_paths.py", "benchmarks/heston_bias.py")
    return {f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in files}


def advance(case, scheme, target, folder):
    """Bring one file up to ``target`` evaluation chunks."""
    path = folder/f"{case}-{scheme}.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["sources"] != source_hash():
            raise RuntimeError(f"{path} was started with other source code; use a new folder.")
        if record["chunks"] >= target:
            return
        evaluation = unpack(record["evaluation"])
    else:
        model, times, strikes = CASES[case][:3]
        width = len(STEPS)*(2+2*len(strikes))
        pilot, evaluation = _Moments(width), _Moments(width)
        add_chunk(pilot, case, scheme, "pilot", 0)
        record = dict(case=case, scheme=scheme, model=model.__dict__, fixing_times=times, strikes=strikes,
                      steps=STEPS, columns="per step size: A, G, arithmetic puts, geometric puts",
                      exact_means=exact_means(case), pilot=pack(pilot), chunks=0, chunk_paths=CHUNK,
                      planned_chunks=CHUNKS[case], root_seed=ROOT_SEED, sources=source_hash(),
                      command=recorded_command(), environment=environment_metadata())
    while record["chunks"] < target:
        start = perf_counter()
        add_chunk(evaluation, case, scheme, "evaluation", record["chunks"])
        record["chunks"] += 1
        record["evaluation"] = pack(evaluation)
        partial = path.with_suffix(".partial")
        write_json(partial, record)
        os.replace(partial, path)
        print(f"{case} {scheme} {record['chunks']}/{CHUNKS[case]} {perf_counter()-start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for share in (FIRST_PASS, 1):
        for case in args.cases:
            for scheme in args.schemes:
                advance(case, scheme, CHUNKS[case]//share, args.output)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
