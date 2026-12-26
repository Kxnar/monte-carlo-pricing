"""Does ``price_to_error`` deliver the error it was asked for?

    python benchmarks/target_study.py run --output results/target-error-v1
    python benchmarks/target_study.py report --output results/target-error-v1

Every Heston contract of split_study.py (cases A to D, 14 strikes) at targets 1e-2, 1e-3, 1e-4 and, in
cases A to C, 1e-5. A cell is up to 200 independent calls, each with its own pilot. The number of calls is
fixed beforehand from the time of one discarded call, so that a cell takes about a minute: 60 seconds
divided by that time, between 10 and 200. A call that is refused because it would need more than 2^22
paths is recorded as refused.

The error of a call is its price minus the reference of results/heston-reference-v1, time-stepping bias included.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter, process_time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from split_study import HESTON, Problem
from mcpricing.target import price_to_error
from mcpricing.workbench_common import environment_metadata, recorded_command, stable_seed, write_json

ROOT_SEED = 20261232
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)
LIMIT = 2**22
SECONDS, FEWEST, MOST = 60, 10, 200


def cell(case, problem, contract, reference, target):
    def call(i):
        cpu = process_time()
        r = price_to_error(problem.model, contract, target, max_paths=LIMIT,
                           seed=stable_seed(ROOT_SEED, case, contract.strike, target, i))
        return r.price-reference, r.standard_errors[0], r.n_paths, r.plain_paths, process_time()-cpu

    start, rows, refused = perf_counter(), [], 0
    try:
        call(-1)
    except ValueError:
        pass
    calls = int(np.clip(SECONDS/(perf_counter()-start), FEWEST, MOST))
    for i in range(calls):
        try:
            rows.append(call(i))
        except ValueError:
            refused += 1
    return dict(strike=contract.strike, target=target, calls=calls, refused=refused, rows=rows,
                columns=("error", "standard_error", "paths", "plain_paths", "cpu_seconds"))


def run(folder):
    for case in HESTON:
        path = folder/f"{case}.json"
        if path.exists():
            continue
        problem, cells = Problem(case), []
        for contract, reference in zip(problem.contracts, problem.prices):
            for target in TARGETS[:3 if case == "D" else 4]:
                cells.append(cell(case, problem, contract, reference, target))
                print(case, contract.strike, target, len(cells[-1]["rows"]), cells[-1]["refused"], flush=True)
        write_json(path, dict(case=case, cells=cells, root_seed=ROOT_SEED, command=recorded_command(),
                              environment=environment_metadata()))


def report(folder):
    print("| Case | Strike | Target | Calls | Refused | Root mean square error / target | Largest standard error / target "
          "| In the reported 95% interval | Paths, median | Plain Monte Carlo | CPU seconds, median |\n|---|"+"---:|"*10)
    for case in HESTON:
        for c in json.loads((folder/f"{case}.json").read_text(encoding="utf-8"))["cells"]:
            head = f"| {case} | {c['strike']:g} | {c['target']:g} | {c['calls']} | {c['refused']} | "
            if not c["rows"]:
                print(head+"| | | | | |")
                continue
            error, own, paths, plain, cpu = np.array(c["rows"]).T
            print(head+f"{math.sqrt(np.mean(error**2))/c['target']:.2f} | {own.max()/c['target']:.2f} | "
                  f"{100*np.mean(abs(error) < 1.96*own):.0f}% | {np.median(paths):,.0f} | {np.median(plain):.1e} | {np.median(cpu):.2f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("run", "report"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (run if args.stage == "run" else report)(args.output)
