"""Interleaved before-vs-after benchmark of whole Asian option prices (Stage 5 of pass 3).

    python benchmarks/whole_price_bench.py run --output results/native-kernel-v3
    python benchmarks/whole_price_bench.py table --output results/native-kernel-v3

Compares backend="numpy" (before pass 3) against backend="native" (after pass 3) interleaved
in random order inside one process over 15 repeats for the six problems of benchmarks/frontier.py
at target standard errors 1e-3, 1e-4 and 1e-5. Records wall-clock and CPU seconds (medians with
quartiles). Above MAX_DIRECT_PATHS, scale only the cost after the known part.
The parity check compares price values at measured budgets, including for Greek calls.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter, process_time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier import PROBLEMS
from split_study import BLOCK, Problem
from mcpricing import conditioning, native, smooth_qmc, split_greeks
from mcpricing.asian import _Moments
from mcpricing.workbench_common import environment_metadata, recorded_command, write_json

TARGETS = (1e-3, 1e-4, 1e-5)
MIN_PATHS = 256
MAX_DIRECT_PATHS = 4 * BLOCK  # 16,384 paths (4 full blocks of 4096)
REPEATS = 15
SEED = 20261226
SPLIT_V1 = Path(__file__).resolve().parents[1] / "results" / "split-v1"


def smooth_variance(problem_name):
    case, strike = PROBLEMS[problem_name]
    data = json.loads((SPLIT_V1 / f"variance-{case}.json").read_text(encoding="utf-8"))
    return float(data["variance"][data["strikes"].index(strike)][4])


def gbm_smooth_price(model, contract, n_paths, seed, backend, block_size=BLOCK):
    gaps = np.diff(contract.fixing_times, prepend=0.0)
    mu_col = ((model.rate - model.dividend - 0.5 * model.volatility**2) * gaps)[:, None]
    sd_col = (model.volatility * np.sqrt(gaps))[:, None]
    rng, moments = np.random.default_rng(seed), _Moments(1)
    z_buf = np.empty((len(gaps), min(block_size, n_paths))) if backend == "native" else None
    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        shape = (len(gaps), n)
        z = rng.standard_normal(out=z_buf) if (z_buf is not None and n == z_buf.shape[1]) else rng.standard_normal(shape)
        vals = conditioning.smoothed_remainder(
            model.spot, contract.strike, np.broadcast_to(mu_col, shape),
            np.broadcast_to(sd_col, shape), z, backend=backend,
        )
        moments.update(vals[:, None])
    known = conditioning.gbm_known_part(model, contract)
    return known + math.exp(-model.rate * contract.maturity) * float(moments.mean[0])


def make_callables(prob, kind, scheme, n_meas):
    model, contract = prob.model, prob.contracts[0]
    if kind == "price" and not prob.heston:
        fn = lambda b: gbm_smooth_price(model, contract, n_meas, SEED, b)
        known = lambda b: conditioning.gbm_known_part(model, contract)
        val_of = lambda r: float(r)
    elif kind == "price":
        fn = lambda b: conditioning.price_heston_asian(model, contract, n_paths=n_meas, seed=SEED, scheme=scheme, backend=b)
        known = lambda b: conditioning.heston_known_part(model, contract, backend=b)
        val_of = lambda r: float(r.price)
    else:
        fn = lambda b: split_greeks.price_with_greeks(model, contract, n_paths=n_meas, seed=SEED, scheme=scheme, backend=b)
        known = lambda b: (split_greeks._gbm_known(model, contract) if not prob.heston
                           else split_greeks._heston_known(model, contract, backend=b))
        val_of = lambda r: float(r.price)
    return fn, known, val_of


def time_pair(fn_before, fn_after, repeats, rng):
    """Interleaved A/B timing of two zero-arg callables; returns dict of wall & cpu arrays (seconds)."""
    # Choose inner loop count so each repeat takes at least ~15 ms on the faster side (or 1 if >= 15 ms).
    t0 = perf_counter()
    fn_after()
    dt = max(perf_counter() - t0, 1e-6)
    inner_a = max(1, min(200, int(0.025 / dt)))
    t0 = perf_counter()
    fn_before()
    dt_b = max(perf_counter() - t0, 1e-6)
    inner_b = max(1, min(100, int(0.025 / dt_b)))

    out = {k: dict(wall=[], cpu=[]) for k in ("before", "after")}
    for _ in range(repeats):
        for tag in rng.permutation(["before", "after"]):
            fn, inner = (fn_before, inner_b) if tag == "before" else (fn_after, inner_a)
            w0, c0 = perf_counter(), process_time()
            for _ in range(inner):
                fn()
            out[tag]["wall"].append((perf_counter() - w0) / inner)
            out[tag]["cpu"].append((process_time() - c0) / inner)
    return out


def stats(samples):
    q1, med, q3 = np.quantile(samples, (0.25, 0.5, 0.75))
    return dict(median=float(med), q1=float(q1), q3=float(q3), mean=float(np.mean(samples)))


def benchmark_all():
    rng = np.random.default_rng(SEED)
    rows = []
    for name, (case, strike) in PROBLEMS.items():
        prob = Problem(case, (strike,))
        var = smooth_variance(name)
        entries = (("price", "exact"), ("price", "qe"), ("greeks", "exact"), ("greeks", "qe")) if prob.heston else (
            ("price", "exact"), ("greeks", "exact"))
        for kind, scheme in entries:
            entry_name = kind if not prob.heston else f"{kind}_{scheme}"
            known_cache = None
            for target in TARGETS:
                n_target = max(MIN_PATHS, math.ceil(var / target**2))
                n_meas = min(n_target, MAX_DIRECT_PATHS)
                scale = n_target / n_meas
                fn, known_fn, val_of = make_callables(prob, kind, scheme, n_meas)
                v_before, v_after = val_of(fn("numpy")), val_of(fn("native"))
                parity = abs(v_before - v_after)
                if parity > 1e-10:
                    raise AssertionError(f"Parity failed on {name} {entry_name}: {parity}")

                raw = time_pair(lambda: fn("numpy"), lambda: fn("native"), REPEATS, rng)
                if scale > 1.0:
                    if known_cache is None:
                        known_cache = time_pair(lambda: known_fn("numpy"), lambda: known_fn("native"), REPEATS, rng)
                    for side in ("before", "after"):
                        for clk in ("wall", "cpu"):
                            k_med = float(np.median(known_cache[side][clk]))
                            raw[side][clk] = [k_med + max(0.0, t - k_med) * scale for t in raw[side][clk]]

                bw, aw = stats(raw["before"]["wall"]), stats(raw["after"]["wall"])
                bc, ac = stats(raw["before"]["cpu"]), stats(raw["after"]["cpu"])
                rows.append(dict(
                    problem=name, entry=entry_name, target_se=target, n_paths=n_target, measured_paths=n_meas,
                    parity_diff=parity, before_wall=bw, after_wall=aw, before_cpu=bc, after_cpu=ac,
                    wall_ratio=bw["median"] / aw["median"],
                    cpu_ratio=bc["mean"] / ac["mean"] if ac["mean"] > 0 else float("nan"),
                ))
        print(f"benchmarked {name}", flush=True)
    return rows


def format_table(rows):
    lines = [
        "Times are extrapolated wherever measured paths are fewer than target paths.",
        "",
        "| Problem | Entry | Target SE | Target paths | Measured paths | Before wall (ms) | After wall (ms) | Wall speedup | Before CPU (ms) | After CPU (ms) | CPU speedup |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fmt = lambda x: f"{1e3 * x:.2f}" if x < 10.0 else f"{1e3 * x:,.1f}"
    cell = lambda s: f"{fmt(s['median'])} [{fmt(s['q1'])}, {fmt(s['q3'])}]"
    for r in rows:
        lines.append(
            f"| {r['problem']} | {r['entry']} | {r['target_se']:.0e} | {r['n_paths']:,} | {r['measured_paths']:,} | "
            f"{cell(r['before_wall'])} | {cell(r['after_wall'])} | {r['wall_ratio']:.2f}x | "
            f"{fmt(r['before_cpu']['mean'])} | {fmt(r['after_cpu']['mean'])} | {r['cpu_ratio']:.2f}x |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("run", "table"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out_json = args.output / "benchmark.json"
    if args.stage == "run":
        rows = benchmark_all()
        write_json(out_json, dict(
            rows=rows, repeats=REPEATS, targets=TARGETS, block_size=BLOCK, max_direct_paths=MAX_DIRECT_PATHS,
            seed=SEED, backend_info=native.backend_info(),
            command=recorded_command(), environment=environment_metadata(),
        ))
        table_md = "# Whole-price before vs after pass 3\n\n" + format_table(rows) + "\n"
        (args.output / "table.md").write_text(table_md, encoding="utf-8")
        print(table_md)
    else:
        rows = json.loads(out_json.read_text(encoding="utf-8"))["rows"]
        print(format_table(rows))


if __name__ == "__main__":
    main()
