"""Cost of a target error for Heston Asian puts: single level, controls, multilevel.

    python benchmarks/heston_study.py pilot    --cases A B C D --output DIR
    python benchmarks/heston_study.py evaluate --cases A B C D --output DIR

Every method follows one rule (mlmc.make_plan). A pilot estimates the bias left at
each step size and the variances; the cheapest plan with |bias| + one standard error
<= target / sqrt(2) is frozen and then run on fresh streams. Coefficients of the
controls come from a third stream and are the same on all levels.

Quantity: the put on the arithmetic average in continuous time. Each estimate is
unbiased for its finest grid only. One observation is one (coupled) path. Cost is
counted in variance steps, production only; the pilot's own cost is stored beside it.
No reference price is read here: files hold estimates, errors are computed later.
Finished configurations are skipped on a restart.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_bias import exact_means
from heston_reference import CASES
from mcpricing.heston_paths import simulate_averages, steps_per_path
from mcpricing.mlmc import LevelStatistics, consistency, level_rates, level_statistics, make_plan, run_plan
from mcpricing.workbench_common import environment_metadata, stable_seed, write_json

ROOT_SEED = 20261227
LEVELS = 6                                    # 1, 2, 4, 8, 16, 32 steps per fixing interval
TARGETS = (.05, .02, .01, .005, .002, .001)
CONTROLS = ("none", "put", "all")             # all: average, geometric average, geometric put
COEFFICIENT_PATHS = 2**16                     # at one step per interval
PILOT_PATHS = dict(A=2**18, B=2**18, C=2**18, D=2**16)
# name: (scheme, controls, single level?)
METHODS = {
    "euler-plain": ("euler", "none", True),
    "euler-put": ("euler", "put", True),
    "euler-all": ("euler", "all", True),
    "euler-mlmc-plain": ("euler", "none", False),
    "euler-mlmc-put": ("euler", "put", False),
    "qe-plain": ("qe", "none", True),
    "qe-put": ("qe", "put", True),
    "qe-all": ("qe", "all", True),
    "qe-mlmc-plain": ("qe", "none", False),
    "qe-mlmc-put": ("qe", "put", False),
    "exact-all": ("exact", "all", True),
    "exact-mlmc-all": ("exact", "all", False),
}
RUNS, MANY_RUNS = 50, 200
MANY_LIMIT, STEP_LIMIT = 2e8, 5e9             # variance steps per configuration, all runs together


def seed(*keys):
    return np.random.default_rng(stable_seed(ROOT_SEED, *keys))


class Problem:
    def __init__(self, case):
        self.model, self.times, strikes = CASES[case][:3]
        self.case, self.strikes, self.means = case, np.array(strikes), exact_means(case)
        self.discount = math.exp(-self.model.rate*self.times[-1])

    def payoffs(self, a, g, strikes):
        """Arithmetic puts (n, K) and centred controls (n, K, 3): A, G and the geometric put."""
        puts = self.discount*np.maximum(strikes-a[:, None], 0)
        exact = np.array(self.means["puts"])[np.searchsorted(self.strikes, strikes)]
        controls = np.empty(puts.shape+(3,))
        controls[..., 0] = (a-self.means["A"])[:, None]
        controls[..., 1] = (g-self.means["G"])[:, None]
        controls[..., 2] = self.discount*np.maximum(strikes-g[:, None], 0)-exact
        return puts, controls

    def coefficients(self, scheme):
        """Frozen least-squares coefficients, shape (len(CONTROLS), K, 3)."""
        rng, parts = seed("coefficients", self.case, scheme), []
        for _ in range(COEFFICIENT_PATHS//4096):
            a, g = simulate_averages(self.model, self.times, (1,), 4096, rng, scheme)
            parts.append(self.payoffs(a[0], g[0], self.strikes))
        puts, controls = (np.concatenate(x) for x in zip(*parts))
        fitted = np.zeros((len(CONTROLS), len(self.strikes), 3))
        for k in range(len(self.strikes)):
            for i, columns in ((1, [2]), (2, [0, 1, 2])):
                design = np.column_stack((np.ones(len(puts)), controls[:, k, columns]))
                fitted[i, k, columns] = np.linalg.lstsq(design, puts[:, k], rcond=None)[0][1:]
        return fitted

    def sampler(self, scheme, strikes, coefficients, coupled=True):
        """Outputs ordered by control set, then strike. ``coefficients`` (sets, len(strikes), 3)."""
        def values(a, g):
            puts, controls = self.payoffs(a, g, strikes)
            return np.concatenate([puts-np.einsum("nkc,kc->nk", controls, c) for c in coefficients], axis=1)

        def sample(level, n, rng):
            pair = coupled and level > 0
            grids = (2**level, 2**(level-1)) if pair else (2**level,)
            a, g = simulate_averages(self.model, self.times, grids, n, rng, scheme)
            fine = values(a[0], g[0])
            return fine, values(a[1], g[1]) if pair else np.zeros_like(fine)
        return sample

    def costs(self, scheme, coupled):
        grids = [(2**l, 2**(l-1)) if coupled and l else (2**l,) for l in range(LEVELS)]
        return [len(self.times)*steps_per_path(g, scheme) for g in grids]


def pilot(case, scheme, folder):
    path = folder/f"pilot-{case}-{scheme}.json"
    if path.exists():
        return
    start, problem = perf_counter(), Problem(case)
    coefficients, n = problem.coefficients(scheme), PILOT_PATHS[case]
    sampler, costs = problem.sampler(scheme, problem.strikes, coefficients), problem.costs(scheme, True)
    statistics = [level_statistics(sampler, l, costs[l], n, seed("pilot", case, scheme, l)) for l in range(LEVELS)]
    outputs = [(c, float(k)) for c in CONTROLS for k in problem.strikes]
    rates = [level_rates(statistics, i) for i in range(len(outputs))]
    write_json(path, dict(
        case=case, scheme=scheme, outputs=outputs, coefficients=coefficients,
        control_order=("A", "G", "geometric put"), statistics=[s.__dict__ for s in statistics],
        consistency=[z.tolist() for z in consistency(statistics)],
        rates=[{name: dict(value=None if math.isnan(r.value) else r.value,
                           error=None if math.isnan(r.error) else r.error, levels=r.levels)
                for name, r in zip(("alpha", "beta"), pair)} for pair in rates],
        pilot_steps=n*sum(costs)+COEFFICIENT_PATHS*len(problem.times), root_seed=ROOT_SEED,
        command=" ".join(sys.argv), environment=environment_metadata()))
    print(f"pilot {case} {scheme} {perf_counter()-start:.0f}s", flush=True)


def load_pilot(case, scheme, folder):
    record = json.loads((folder/f"pilot-{case}-{scheme}.json").read_text(encoding="utf-8"))
    statistics = [LevelStatistics(**{k: np.array(v) if isinstance(v, list) else v for k, v in s.items()})
                  for s in record["statistics"]]
    return statistics, np.array(record["coefficients"])


def configurations(case, folder):
    """Every method, strike and target with its frozen plan, cheapest first."""
    problem, rows = Problem(case), []
    for method, (scheme, control, single) in METHODS.items():
        statistics, coefficients = load_pilot(case, scheme, folder)
        for k, strike in enumerate(problem.strikes):
            output = CONTROLS.index(control)*len(problem.strikes)+k
            for target in TARGETS:
                plan = make_plan(statistics, target, output=output, single_level=single,
                                 single_costs=problem.costs(scheme, False))
                rows.append(dict(method=method, strike=float(strike), target=target, plan=plan,
                                 coefficients=coefficients[CONTROLS.index(control), k][None, None]))
    return problem, sorted(rows, key=lambda r: r["plan"].predicted_cost)


def evaluate(case, folder):
    path = folder/f"runs-{case}.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(
        case=case, root_seed=ROOT_SEED, step_limit=STEP_LIMIT, configurations=[],
        command=" ".join(sys.argv), environment=environment_metadata())
    done = {(r["method"], r["strike"], r["target"]) for r in record["configurations"]}
    problem, rows = configurations(case, folder)
    for row in rows:
        key, plan = (row["method"], row["strike"], row["target"]), row["plan"]
        if key in done:
            continue
        scheme, _, single = METHODS[row["method"]]
        runs = MANY_RUNS if MANY_RUNS*plan.predicted_cost <= MANY_LIMIT else RUNS
        result = dict(method=key[0], strike=key[1], target=key[2], plan=plan.__dict__, runs=0,
                      status="not run: over the step limit")
        start = perf_counter()
        if runs*plan.predicted_cost <= STEP_LIMIT:
            sampler = problem.sampler(scheme, np.array([row["strike"]]), row["coefficients"], not single)
            costs = problem.costs(scheme, not single)
            estimates = [run_plan(sampler, plan, costs, seed("evaluation", case, *key, i)) for i in range(runs)]
            result.update(runs=runs, status="ok", values=[e.value for e in estimates],
                          standard_errors=[e.standard_error for e in estimates],
                          bias_bound=estimates[0].bias_bound, cost=estimates[0].cost)
        record["configurations"].append(result)
        partial = path.with_suffix(".partial")
        write_json(partial, record)
        os.replace(partial, path)
        print(case, *key, "finest", plan.finest, result["status"], f"{perf_counter()-start:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("pilot", "evaluate"))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for case in args.cases:
        if args.stage == "pilot":
            for scheme in ("exact", "qe", "euler"):
                pilot(case, scheme, args.output)
        else:
            evaluate(case, args.output)
    print(args.stage, "complete", flush=True)


if __name__ == "__main__":
    main()
