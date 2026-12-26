"""Profile whole arithmetic Asian option prices by component (Stage 2 of pass 3).

    python benchmarks/profile_whole_price.py run --output results/native-kernel-v3
    python benchmarks/profile_whole_price.py table --output results/native-kernel-v3

Profiles the six problems of benchmarks/frontier.py at standard errors 1e-3, 1e-4, 1e-5 for:
  - GBM smooth price (conditioning.gbm_known_part + smoothed_remainder; conditioning has no price_asian)
  - conditioning.price_heston_asian (scheme="exact" and scheme="qe")
  - split_greeks.price_with_greeks (default scheme="exact" under Heston)

Each component is timed in a tight repeat loop until at least 0.12 s elapses so Windows
process_time() (1/64 s ticks) is resolved cleanly. For path counts above MAX_DIRECT_PATHS,
simulation components are measured on MAX_DIRECT_PATHS (8 blocks of 4096) and scaled linearly.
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
from mcpricing import conditioning, split_greeks
from mcpricing.asian import _Moments
from mcpricing.heston_paths import _qe, _trapezoid, exact_variance
from mcpricing.workbench_common import environment_metadata, recorded_command, write_json

TARGETS = (1e-3, 1e-4, 1e-5)
MIN_PATHS = 256
MAX_DIRECT_PATHS = 8 * BLOCK  # 32,768 paths: 8 full blocks of 4096
SEED = 20261226
SPLIT_V1 = Path(__file__).resolve().parents[1] / "results" / "split-v1"


def smooth_variance(problem_name):
    case, strike = PROBLEMS[problem_name]
    data = json.loads((SPLIT_V1 / f"variance-{case}.json").read_text(encoding="utf-8"))
    return float(data["variance"][data["strikes"].index(strike)][4])


def measure(fn, min_seconds=0.12, max_repeats=5000):
    """Return (wall_seconds, cpu_seconds, repeats) per call of fn()."""
    fn()  # warm up
    repeats = 0
    w0, c0 = perf_counter(), process_time()
    while repeats < 3 or (perf_counter() - w0 < min_seconds and repeats < max_repeats):
        fn()
        repeats += 1
    w1, c1 = perf_counter(), process_time()
    return (w1 - w0) / repeats, (c1 - c0) / repeats, repeats


def gbm_smooth_price(model, contract, n_paths, seed, block_size=BLOCK):
    """Whole GBM smooth price matching conditioning.py's split estimator."""
    gaps = np.diff(contract.fixing_times, prepend=0.0)
    mu_col = ((model.rate - model.dividend - 0.5 * model.volatility**2) * gaps)[:, None]
    sd_col = (model.volatility * np.sqrt(gaps))[:, None]
    rng, moments = np.random.default_rng(seed), _Moments(1)
    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        shape = (len(gaps), n)
        vals = conditioning.smoothed_remainder(
            model.spot, contract.strike, np.broadcast_to(mu_col, shape),
            np.broadcast_to(sd_col, shape), rng.standard_normal(shape),
        )
        moments.update(vals[:, None])
    known = conditioning.gbm_known_part(model, contract)
    disc = math.exp(-model.rate * contract.maturity)
    return known + disc * float(moments.mean[0])


def profile_sim_block(model, contract, n, kind, scheme):
    """Measure one simulation block of size n: (normals, variance, remainder) in (wall, cpu)."""
    times = np.asarray(contract.fixing_times, dtype=float)
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    heston = not hasattr(model, "volatility")
    rng = np.random.default_rng(SEED)

    if not heston:
        shape = (m, n)
        mu_col = ((model.rate - model.dividend - 0.5 * model.volatility**2) * gaps)[:, None]
        sd_col = (model.volatility * np.sqrt(gaps))[:, None]
        means = np.broadcast_to(mu_col, shape)
        sds = np.broadcast_to(sd_col, shape)
        w_norm, c_norm, _ = measure(lambda: rng.standard_normal(shape))
        w_var, c_var = 0.0, 0.0
        z = rng.standard_normal(shape)
    else:
        if scheme == "exact":
            w_norm, c_norm, _ = measure(lambda: rng.standard_normal((m, n)))
            def run_var():
                v = np.full(n, model.v0)
                out_m, out_s = np.empty((m, n)), np.empty((m, n))
                for k, gap in enumerate(gaps):
                    path = exact_variance(model, v, gap, 1, rng)
                    v = path[-1]
                    drift, area = _trapezoid(model, path, gap)
                    out_m[k] = (model.rate - model.dividend) * gap + drift
                    out_s[k] = np.sqrt((1.0 - model.rho**2) * area)
                return out_m, out_s
            w_var, c_var, _ = measure(run_var)
            means, sds = run_var()
        else:  # qe
            w_norm, c_norm, _ = measure(lambda: (rng.standard_normal((m, 1, n)), rng.standard_normal((m, n))))
            vz = rng.standard_normal((m, 1, n))
            def run_var():
                v = np.full(n, model.v0)
                out_m, out_s = np.empty((m, n)), np.empty((m, n))
                for k, gap in enumerate(gaps):
                    v, drift, area = _qe(model, v, gap, vz[k])
                    out_m[k] = (model.rate - model.dividend) * gap + drift
                    out_s[k] = np.sqrt((1.0 - model.rho**2) * area)
                return out_m, out_s
            w_var, c_var, _ = measure(run_var)
            means, sds = run_var()
        z = rng.standard_normal((m, n))

    if kind == "greeks":
        def run_rem():
            sm, ss = split_greeks.scale_moments(model, gaps, means, sds)
            return split_greeks.remainder_derivatives(model.spot, contract.strike, means, sds, z, sm, ss)
        w_rem, c_rem, _ = measure(run_rem)
    else:
        w_rem, c_rem, _ = measure(lambda: conditioning.smoothed_remainder(model.spot, contract.strike, means, sds, z))

    return (w_norm, c_norm), (w_var, c_var), (w_rem, c_rem)


def profile_entry(name, kind, scheme):
    case, strike = PROBLEMS[name]
    prob = Problem(case, (strike,))
    model, contract = prob.model, prob.contracts[0]
    var = smooth_variance(name)

    if kind == "greeks":
        known_fn = (split_greeks._heston_known if prob.heston else split_greeks._gbm_known)
        w_known, c_known, _ = measure(lambda: known_fn(model, contract))
        whole_fn = lambda n: split_greeks.price_with_greeks(model, contract, n_paths=n, seed=SEED, scheme=scheme)
    elif prob.heston:
        w_known, c_known, _ = measure(lambda: conditioning.heston_known_part(model, contract))
        whole_fn = lambda n: conditioning.price_heston_asian(model, contract, n_paths=n, seed=SEED, scheme=scheme)
    else:
        w_known, c_known, _ = measure(lambda: conditioning.gbm_known_part(model, contract))
        whole_fn = lambda n: gbm_smooth_price(model, contract, n, SEED)

    block_cache = {}
    rows = []
    for target in TARGETS:
        n_target = max(MIN_PATHS, math.ceil(var / target**2))
        n_meas = min(n_target, MAX_DIRECT_PATHS)
        scale = n_target / n_meas
        w_whole, c_whole, reps = measure(lambda: whole_fn(n_meas))
        # Component breakdown across blocks of n_meas
        n_full, rem = divmod(n_meas, BLOCK)
        parts = []
        if n_full:
            if BLOCK not in block_cache:
                block_cache[BLOCK] = profile_sim_block(model, contract, BLOCK, kind, scheme)
            parts.append((n_full, block_cache[BLOCK]))
        if rem:
            if rem not in block_cache:
                block_cache[rem] = profile_sim_block(model, contract, rem, kind, scheme)
            parts.append((1, block_cache[rem]))

        comp = {}
        for idx, cname in enumerate(("normals", "variance", "remainder")):
            w_sum = sum(cnt * p[idx][0] for cnt, p in parts) * scale
            c_sum = sum(cnt * p[idx][1] for cnt, p in parts) * scale
            comp[cname] = (w_sum, c_sum)

        w_sim_whole = max(0.0, w_whole - w_known) * scale
        c_sim_whole = max(0.0, c_whole - c_known) * scale
        w_total = w_known + w_sim_whole
        c_total = c_known + c_sim_whole
        w_other = w_total - w_known - sum(v[0] for v in comp.values())
        c_other = c_total - c_known - sum(v[1] for v in comp.values())

        rows.append(dict(
            problem=name, entry=kind if not prob.heston else f"{kind}_{scheme}",
            target_se=target, n_paths=n_target, measured_paths=n_meas, repeats=reps,
            cpu=dict(known=c_known, normals=comp["normals"][1], variance=comp["variance"][1],
                     remainder=comp["remainder"][1], other=c_other, total=c_total),
            wall=dict(known=w_known, normals=comp["normals"][0], variance=comp["variance"][0],
                      remainder=comp["remainder"][0], other=w_other, total=w_total),
        ))
    return rows


def format_table(rows, clock="cpu"):
    lines = [
        f"| Problem | Entry | Target SE | Paths | Known (ms) | Normals (ms) | Variance (ms) | Remainder (ms) | Other (ms) | Total (ms) | Largest |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        t = r[clock]
        parts = {k: t[k] for k in ("known", "normals", "variance", "remainder", "other")}
        top_k = max(parts, key=parts.get)
        pct = 100.0 * parts[top_k] / t["total"] if t["total"] > 0 else 0.0
        ms = lambda x: f"{1e3 * x:.2f}" if abs(x) < 10.0 else f"{1e3 * x:,.1f}"
        lines.append(
            f"| {r['problem']} | {r['entry']} | {r['target_se']:.0e} | {r['n_paths']:,} | "
            f"{ms(t['known'])} | {ms(t['normals'])} | {ms(t['variance'])} | {ms(t['remainder'])} | "
            f"{ms(t['other'])} | {ms(t['total'])} | {top_k} ({pct:.0f}%) |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("run", "table"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--filename", default="profile-before.json")
    args = parser.parse_args()
    out_json = args.output / args.filename
    if args.stage == "run":
        rows = []
        for name in PROBLEMS:
            heston = PROBLEMS[name][0] in "ABCD"
            if heston:
                for kind, scheme in (("price", "exact"), ("price", "qe"), ("greeks", "exact")):
                    rows.extend(profile_entry(name, kind, scheme))
            else:
                for kind in ("price", "greeks"):
                    rows.extend(profile_entry(name, kind, "exact"))
            print(f"profiled {name}", flush=True)
        write_json(out_json, dict(rows=rows, targets=TARGETS, block_size=BLOCK, max_direct_paths=MAX_DIRECT_PATHS,
                                  seed=SEED, command=recorded_command(), environment=environment_metadata()))
        out_md = out_json.with_suffix(".md")
        out_md.write_text("# Whole-price CPU profile (baseline before pass 3)\n\n" + format_table(rows, "cpu") + "\n",
                          encoding="utf-8")
        print(format_table(rows, "cpu"))
    else:
        rows = json.loads(out_json.read_text(encoding="utf-8"))["rows"]
        print(format_table(rows, "cpu"))


if __name__ == "__main__":
    main()
