"""Tables from the moment files of heston_bias.py.

    python benchmarks/heston_bias_report.py --input DIR --output FILE.csv

For X = P (arithmetic put), G (geometric put), Q_put = P - b (G - g) and
Q_all = P - c . (A - E A, G_avg - E G_avg, G - g), with b and c from the pilot moments
at one step per interval:

    bias        E[X_h] minus the truth, standard error over paths;
    difference  E[X_h - X_{h/32}], both grids on the same paths, far less noisy.

The truth for G is the transform, for the others the deterministic references in
REFERENCES (docs/REFERENCE_PRICES.md). ``ratio`` is Var(P_h) / Var(X_h).
"""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcpricing.workbench_common import write_csv

# Puts from heston_asian_reference.py, stable to about 1e-6 or better.
REFERENCES = {
    "A": {80.: .259024981, 100.: 3.970886534, 120.: 18.038395652},
    "B": {80.: .224265580, 100.: 3.368387966, 120.: 20.035456717},
    "C": {80.: .792350514, 100.: 3.284086195, 120.: 20.001475556},
    "D": {60.: .533761815, 80.: 2.118527618, 100.: 5.816439260, 120.: 12.455157143, 140.: 22.161808576},
}


def linear(moments, weights):
    """Mean, its standard error and the variance of a linear combination of the columns."""
    variance = float(weights @ np.array(moments["covariance"]) @ weights)
    return float(weights @ np.array(moments["mean"])), math.sqrt(max(variance, 0)/moments["paths"]), variance


def rows(record):
    strikes, steps, means = record["strikes"], record["steps"], record["exact_means"]
    n, width = len(strikes), 2+2*len(strikes)
    total = width*len(steps)
    covariance = np.array(record["pilot"]["covariance"])
    last = (len(steps)-1)*width                            # one step per interval
    for k, strike in enumerate(strikes):
        p, g = 2+k, 2+n+k
        fits = {"Q_put": [g], "Q_all": [0, 1, g]}
        known = {0: means["A"], 1: means["G"], g: means["puts"][k]}
        combinations = {"P": {p: 1.}, "G": {g: 1.}}
        for name, columns in fits.items():
            c = last+np.array(columns)
            b = np.linalg.solve(covariance[np.ix_(c, c)], covariance[c, last+p])
            combinations[name] = {p: 1., **dict(zip(columns, -b))}
        for name, terms in combinations.items():
            reference = REFERENCES[record["case"]][strike]
            truth = known[g] if name == "G" else reference+sum(terms.get(c, 0)*known[c] for c in known)
            def weights(i):
                w = np.zeros(total)
                for column, value in terms.items():
                    w[i*width+column] = value
                return w
            for i, count in enumerate(steps):
                mean, error, variance = linear(record["evaluation"], weights(i))
                plain = linear(record["evaluation"], np.eye(total)[i*width+p])[2]
                shift, shift_error, _ = linear(record["evaluation"], weights(i)-weights(0))
                yield dict(case=record["case"], scheme=record["scheme"], strike=strike, quantity=name,
                           steps=count, paths=record["evaluation"]["paths"], bias=mean-truth, bias_error=error,
                           difference=shift, difference_error=shift_error, ratio=plain/variance)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = []
    for path in sorted(args.input.glob("[A-D]-*.json")):
        table += rows(json.loads(path.read_text(encoding="utf-8")))
    write_csv(args.output, table)
    print(len(table), "rows")


if __name__ == "__main__":
    main()
