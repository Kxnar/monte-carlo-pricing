"""Direct comparison at fixed budgets. Run on a quiet machine with one BLAS thread.

    python benchmarks/matched_accuracy.py --output local-results/matched.json

The 32 independent pairs use new seeds, distinct from the earlier budget check.
An observed RMSE includes any bias relative to the deterministic price. A ratio
compares these budgets only, not the minimum times to reach the target.
"""
import argparse
import json
from pathlib import Path
import statistics

from study_records import load_record
from frontier import estimate, PILOT_BLOCKS, BLOCK, ROOT_SEED
from mcpricing.workbench_common import environment_metadata, recorded_command

CASE = "monthly-K100"
BUDGETS = {"geometric": 4_000_000, "smooth": 1_024}
TARGET = 1e-4
PAIRS = 32
FIRST_RUN = 31_000
REFERENCE = Path(__file__).resolve().parents[1] / "results/frontier-v1/frontier-monthly-K100.json"


def compare(pairs, reference, target):
    """Keep errors for both estimators, even when a timing comparison fails."""
    rmse = {m: statistics.mean((pair[m]["price"] - reference)**2 for pair in pairs)**0.5
            for m in BUDGETS}
    result = {"rmse": rmse}
    if all(error <= target for error in rmse.values()):
        result["median_seconds"] = {
            m: statistics.median(pair[m]["seconds"] for pair in pairs) for m in BUDGETS
        }
        ratios = [pair["geometric"]["seconds"] / pair["smooth"]["seconds"] for pair in pairs]
        result["median_paired_ratio"] = statistics.median(ratios)
    return result


def run():
    reference = load_record(REFERENCE)["reference"]
    pairs = []
    for i in range(-1, PAIRS):  # discard one warm-up per method
        pair = {"run": FIRST_RUN + i}
        for method in (BUDGETS if i % 2 else reversed(BUDGETS)):
            price, se, setup, elapsed = estimate(CASE, method, BUDGETS[method], pair["run"])
            pair[method] = dict(price=price, sampling_se=se, setup_seconds=setup, seconds=elapsed)
        if i >= 0:
            pairs.append(pair)
    return dict(problem=CASE, reference=reference, target=TARGET, paths=BUDGETS,
                pilot_paths=PILOT_BLOCKS * BLOCK, root_seed=ROOT_SEED, pairs=pairs,
                summary=compare(pairs, reference, TARGET), environment=environment_metadata(),
                command=recorded_command())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"{output} already exists")
    record = run()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(record["summary"], indent=2))
