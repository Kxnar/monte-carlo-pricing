"""Export the recorded gamma estimates and intervals for the offline plot."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from benchmarks import first_shock as study


def replay():
    folder = study.ROOT / "results"
    cases, runs = study.read_data(folder / "first-shock-v1")
    with gzip.open(folder / "first-shock-survival-v1/runs.csv.gz", "rt", encoding="utf-8") as stream:
        survival = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    for i, case in enumerate(cases):
        series = []
        for method in (*study.METHODS, "survival"):
            rows = [r for r in (survival if method == "survival" else runs) if r["case"] == i]
            key = "gamma" if method == "survival" else f"{method}_gamma"
            if [r["rep"] for r in rows] != list(range(study.REPEATS)):
                raise ValueError(f"Missing {method} data in case {i}")
            series.append([[float(f"{r[key]:.8g}"), float(f"{math.sqrt(r[key+'_var']/study.N):.8g}")]
                           for r in rows])
        yield dict(barrier=int(case["barrier"]), vol=round(100*case["volatility"]),
                   dates=int(case["dates"]), gamma=case["gamma"], series=series)


def script():
    rows = [json.dumps(row, separators=(",", ":"), allow_nan=False) for row in replay()]
    return "const gammaStudy = [\n" + ",\n".join(rows) + "\n];\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(script(), encoding="utf-8")
