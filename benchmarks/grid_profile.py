"""Profile the original price calls, then time paired original and prepared calls."""
import argparse
import cProfile
import json
from pathlib import Path
import pstats
from statistics import median

from contract_grid import Clock, METHODS, cases, sample, stable_seed
from mcpricing.smooth_qmc import price_asian_smooth_rqmc

ROOT_SEED = 8675309
ROTATED = "Rotated split"
SIZES = (16, 64, 256, 1024)


def original(model, put, method, paths, seed):
    if method == ROTATED:
        return price_asian_smooth_rqmc(model, put, paths//4, 4, seed, backend="numpy").price
    return sample(model, put, method, paths, seed, slope=1.)


def profile(clock):
    rows = []
    for name, _, model, put in cases():
        if name not in ("G01", "G23", "T8"):
            continue
        for method in (*METHODS, ROTATED):
            for paths in SIZES:
                args = model, put, method, paths
                clock.measure(original, *args, 1)
                profiler = cProfile.Profile()
                loads = []
                for i in range(16):
                    seed = stable_seed(ROOT_SEED, name, method, paths, i)
                    loads.append(clock.measure(profiler.runcall, original, *args, seed)[2])
                stats = pstats.Stats(profiler)
                costs = {f"{Path(f).name}:{line}:{fn}": round(cumulative*1e6/16, 2)
                         for (f, line, fn), (_, _, _, cumulative, _) in stats.stats.items()
                         if fn in ("_band", "smoothed_remainder", "draw", "gbm_known_part", "geometric_put",
                                   "brownian_matrix", "norm_ppf", "_sobol_rows", "_scramble", "averages",
                                   "complement_matrix", "widen", "randomised_means", "original")}
                rows.append(dict(case=name, method=method, paths=paths, loads=loads, cumulative_us=costs))
    return rows


def compare(clock):
    from mcpricing.prepared import prepare
    rows = []
    for name, _, model, put in cases():
        if name not in ("G01", "G23", "T8"):
            continue
        for method in (*METHODS, ROTATED):
            prepared, setup, load = clock.measure(prepare, model, put, method)
            for paths in SIZES:
                pairs = []
                for i in range(-1, 32):
                    seed = stable_seed(ROOT_SEED, "pairs", name, method, paths, i)
                    calls = [(original, model, put, method, paths, seed), (prepared, paths, seed, 1.)]
                    pair = [clock.measure(*args) for args in (reversed(calls) if i % 2 else calls)]
                    old, new = pair[::-1] if i % 2 else pair
                    if abs(old[0]-new[0]) > 1e-10:
                        raise ArithmeticError((name, method, paths, seed, old, new))
                    if i >= 0:
                        pairs.append([old, new])
                rows.append(dict(case=name, method=method, paths=paths, setup_ns=setup, load=load, pairs=pairs))
                print(name, method, paths, round(median(a[1]/b[1] for a, b in pairs), 2), flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["profile", "compare"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    args = parser.parse_args()
    with args.lock.open("a") as lock:
        result = (profile if args.stage == "profile" else compare)(Clock(lock))
    with args.output.open("x") as file:
        json.dump(result, file, allow_nan=False, separators=(",", ":"))
