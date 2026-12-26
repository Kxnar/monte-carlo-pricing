"""Summary tables for heston_study.py.

    python benchmarks/heston_report.py --bias BIAS_DIR --study STUDY_DIR --output DIR

summary.csv    every configuration: plan, cost, achieved error against the deterministic
               reference, misses, interval coverage, and the skipped ones.
rates.csv      alpha from the bias grid and beta from the pilots, blank when not resolved.
speed.csv      seconds per path and per variance step for each scheme and level.
crossover.csv  PREDICTED costs of single level and multilevel for targets down to 1e-5,
               from the variances and biases of the bias grid. Nothing was run there.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heston_bias_report import linear, references
from heston_reference import CASES
from heston_study import COEFFICIENT_PATHS, CONTROLS, LEVELS, METHODS, PILOT_PATHS
from mcpricing.heston_paths import steps_per_path
from mcpricing.mlmc import LevelStatistics, fit_rate, make_plan
from mcpricing.workbench_common import write_csv

SMALL_TARGETS = (1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5)
# 95% point of sqrt(chi2_n / n): what sampling noise alone does to an RMSE over n runs.
NOISE_LIMIT = {50: 1.162, 200: 1.081}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def path_seconds(timing, clock):
    """Seconds per path by (scheme, coupled, level): median wall-clock or mean CPU time."""
    pick = (lambda r: r["seconds"][1]) if clock == "wall" else (lambda r: r["cpu_seconds"])
    return {(r["scheme"], r["coupled"], r["level"]): pick(r) for r in timing["per_path"]}


def pilot_seconds(timing, scheme, clock):
    """One pilot serves every strike, control set and target of a case and scheme."""
    per_path, n = path_seconds(timing, clock), PILOT_PATHS[timing["case"]]
    return COEFFICIENT_PATHS*per_path[scheme, False, 0]+n*sum(per_path[scheme, bool(l), l] for l in range(LEVELS))


def speed(study):
    for path in sorted(study.glob("timing-?.json")):
        timing = load(path)
        fixings = len(CASES[timing["case"]][1])
        for r in timing["per_path"]:
            grids = (2**r["level"], 2**(r["level"]-1)) if r["coupled"] else (2**r["level"],)
            low, middle, high = r["seconds"]
            steps = fixings*steps_per_path(grids, r["scheme"])
            yield dict(case=timing["case"], scheme=r["scheme"], coupled=r["coupled"], steps_per_fixing=grids[0],
                       path_seconds_quartile_1=low, path_seconds_median=middle, path_seconds_quartile_3=high,
                       path_cpu_seconds=r["cpu_seconds"], nanoseconds_per_variance_step=1e9*middle/steps,
                       cpu_nanoseconds_per_variance_step=1e9*r["cpu_seconds"]/steps)


def plan_seconds(timing, scheme, single, plan, clock):
    """Seconds for the plan's paths: sum of N_l times the time per path on level l."""
    per_path = path_seconds(timing, clock)
    return sum(n*per_path[scheme, bool(l) and not single, l] for l, n in enumerate(plan["samples"]) if n)


def summary(study):
    for path in sorted(study.glob("runs-?.json")):
        record = load(path)
        case, timing = record["case"], study/f"timing-{path.stem[-1]}.json"
        timing, truths = load(timing) if timing.exists() else None, references(case)
        for r in sorted(record["configurations"], key=lambda r: (r["strike"], r["method"], -r["target"])):
            plan, (scheme, control, single) = r["plan"], METHODS[r["method"]]
            row = dict(case=case, strike=r["strike"], scheme=scheme, controls=control,
                       levels="single" if single else "multi", target=r["target"], finest_steps=2**plan["finest"],
                       bias_target_met=plan["met"], paths=sum(plan["samples"]), variance_steps=plan["predicted_cost"],
                       seconds=plan_seconds(timing, scheme, single, plan, "wall") if timing else "",
                       cpu_seconds=plan_seconds(timing, scheme, single, plan, "cpu") if timing else "",
                       pilot_seconds=pilot_seconds(timing, scheme, "wall") if timing else "",
                       pilot_cpu_seconds=pilot_seconds(timing, scheme, "cpu") if timing else "", status=r["status"], runs=r["runs"], rmse="", rmse_over_target="", mean_error="",
                       missed="", missed_beyond_noise="", interval_coverage="")
            if r["runs"]:
                errors = np.array(r["values"])-truths[r["strike"]]
                ratio = math.sqrt(np.mean(errors**2))/r["target"]
                half = 1.96*np.array(r["standard_errors"])+r["bias_bound"]
                row.update(rmse=ratio*r["target"], rmse_over_target=ratio, mean_error=errors.mean(),
                           missed=ratio > 1, missed_beyond_noise=ratio > NOISE_LIMIT[r["runs"]],
                           interval_coverage=float(np.mean(np.abs(errors) <= half)))
            yield row


def grid_statistics(record, k, control):
    """Level statistics of the bias grid, with coefficients from its pilot.

    Its grids share paths, so corrections on different levels are not independent
    and the standard error of a summed bias is approximate.
    """
    n = len(record["strikes"])
    width, total = 2+2*n, len(record["evaluation"]["mean"])
    p, columns = 2+k, {"none": [], "put": [2+n+k], "all": [0, 1, 2+n+k]}[control]
    covariance = np.array(record["pilot"]["covariance"])
    c, last = total-width+np.array(columns, dtype=int), total-width
    b = np.linalg.solve(covariance[np.ix_(c, c)], covariance[c, last+p]) if columns else []
    one = lambda x: np.array([x])
    def weights(level):
        w = np.zeros(total)
        w[(LEVELS-1-level)*width+p] = 1
        w[(LEVELS-1-level)*width+np.array(columns, dtype=int)] = -np.array(b)
        return w
    result = []
    for l in range(LEVELS):
        fine, coarse = weights(l), weights(l-1) if l else np.zeros(total)
        mean, _, variance = linear(record["evaluation"], fine-coarse)
        fine_mean, _, fine_variance = linear(record["evaluation"], fine)
        coarse_mean, _, coarse_variance = linear(record["evaluation"], coarse)
        cost = len(record["fixing_times"])*steps_per_path((2**l, 2**(l-1)) if l else (1,), record["scheme"])
        result.append(LevelStatistics(l, record["evaluation"]["paths"], cost, one(mean), one(variance), one(np.nan),
                                      one(fine_mean), one(fine_variance), one(coarse_mean), one(coarse_variance)))
    return result


def rates(bias, study):
    blank = lambda x: "" if x is None or math.isnan(x) else x
    for path in sorted(bias.glob("[A-D]-*.json")):
        record, pilot = load(path), load(study/f"pilot-{path.stem}.json")
        for k, strike in enumerate(record["strikes"]):
            for control in CONTROLS:
                statistics = grid_statistics(record, k, control)
                alpha = fit_rate(range(1, LEVELS), [s.mean[0] for s in statistics[1:]],
                                 [math.sqrt(s.variance[0]/s.samples) for s in statistics[1:]])
                output = pilot["outputs"].index([control, strike])
                beta = pilot["rates"][output]["beta"]
                yield dict(case=record["case"], strike=strike, scheme=record["scheme"], controls=control,
                           alpha=blank(alpha.value), alpha_error=blank(alpha.error), alpha_levels=len(alpha.levels),
                           beta=blank(beta["value"]), beta_error=blank(beta["error"]), beta_levels=len(beta["levels"]),
                           largest_kurtosis=max(s["kurtosis"][output] for s in pilot["statistics"][1:]),
                           largest_consistency_z=max(abs(z[output]) for z in pilot["consistency"]))


def crossover(bias):
    for path in sorted(bias.glob("[A-D]-*.json")):
        record = load(path)
        single_costs = [len(record["fixing_times"])*2**l for l in range(LEVELS)]
        for k, strike in enumerate(record["strikes"]):
            for control in CONTROLS:
                statistics = grid_statistics(record, k, control)
                for target in SMALL_TARGETS:
                    one = make_plan(statistics, target, single_level=True, single_costs=single_costs)
                    many = make_plan(statistics, target)
                    yield dict(case=record["case"], strike=strike, scheme=record["scheme"], controls=control,
                               target=target, bias_target_met=one.met, single_steps=2**one.finest,
                               single_cost=one.predicted_cost, multi_steps=2**many.finest,
                               multi_cost=many.predicted_cost, single_over_multi=one.predicted_cost/many.predicted_cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("bias", "study", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for name, rows in (("summary", summary(args.study)), ("speed", speed(args.study)),
                       ("rates", rates(args.bias, args.study)), ("crossover", crossover(args.bias))):
        write_csv(args.output/f"{name}.csv", rows)


if __name__ == "__main__":
    main()
