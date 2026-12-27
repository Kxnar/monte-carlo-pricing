"""Reprice archived v2 split holdouts with both conditional integrals."""
import argparse
import csv
import json
import lzma
from pathlib import Path
from unittest.mock import patch

import numpy as np

from contract_grid_v2 import BUDGETS, HOLDOUT, ROOT, ROOT_SEED, rmse, stable_seed
from mcpricing import prepared
from mcpricing.conditional_cdf import cdf_remainder
from mcpricing.gbm import GBM, AsianPut


def alternative(spot, strike, drift, sd):
    def integrand(z):
        return cdf_remainder(spot, strike, np.broadcast_to(drift, z.shape),
                             np.broadcast_to(sd, z.shape), z)
    return integrand


def replay(case, method, runs):
    name = case["name"]
    model, put = GBM(**case["model"]), AsianPut(**case["put"])
    paths = BUDGETS[len(runs["pilots"])-1]
    sampler = "MC" if method == "split" else "Sobol"
    original = prepared.prepare(model, put, method)
    with patch.object(prepared, "_conditional", alternative):
        check = prepared.prepare(model, put, method)
    held = runs["holdout"]
    if len(held) != HOLDOUT:
        raise ValueError(f"Missing holdout for {name} {method}")
    prices = []
    for i, row in enumerate(held):
        seed = stable_seed(ROOT_SEED, name, sampler, "holdout", i)
        prices.append((row[0], original(paths, seed), check(paths, seed)))
    archive, six, cdf = np.array(prices).T
    diff = abs(archive-six).max()
    if not np.isfinite(prices).all() or diff > 1e-10:
        raise ArithmeticError(f"Replay mismatch {name} {method}: {diff}")
    ref, target = case["reference"], case["target"]
    before, after = rmse(held, ref), rmse(cdf[:, None], ref)
    return dict(case=name, method=method, paths=paths, target=target,
                replay_max=diff, changed=np.count_nonzero(cdf != six),
                max_shift=abs(cdf-six).max(), trial=abs(cdf-six).argmax(),
                archived_rmse=before, cdf_rmse=after, change=after-before,
                flipped=(before <= target) != (after <= target))


def run(folder):
    with lzma.open(ROOT/"results/contract-grid-v2/runs.json.xz", "rt") as f:
        data = json.load(f)
    if data["seed"] != ROOT_SEED or len(data["cases"]) != 80:
        raise ValueError("Wrong v2 archive")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"replay.csv").open("x", newline="") as f:
        writer = None
        for case in data["cases"]:
            for method in ("split", "Sobol split", "Rotated split"):
                row = replay(case, method, case["methods"][method])
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(case["name"], flush=True)


def scaling(folder):
    """Recompute only the smooth gain column using the original 64 groups."""
    import split_study as split

    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"scaling.csv").open("x", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["family", "vol_or_scale", "archive", "six", "cdf", "relative_shift"])
        for family, models in split.LAWS.items():
            data = json.loads((ROOT/f"results/scaling-law-v1/law-{family}.json").read_text())
            for i, (model, row) in enumerate(zip(models, data["rows"], strict=True)):
                rng = np.random.default_rng(stable_seed(data["root_seed"], "law", family, i))
                groups = []
                put = split.LAW_CONTRACT
                for _ in range(split.GROUPS):
                    mu, sd, z = split.draw(model, put.fixing_times, 4*split.BLOCK, rng)
                    args = model.spot, put.strike, mu[0], sd[0], z
                    a, _ = split.averages(model.spot, mu[0], sd[0], z)
                    plain = np.maximum(put.strike-a, 0)
                    six = split.smoothed_remainder(*args, backend="numpy")
                    cdf = cdf_remainder(*args)
                    groups.append([v.var(ddof=1) for v in (plain, six, cdf)])
                total = np.sum(groups, axis=0)
                original, checked = total[0]/total[1:]
                size = row["model"]["volatility" if family == "gbm" else "scale"]
                out.writerow([family, size, row["simulated"][-1], original, checked, checked/original-1])
                f.flush()
                print(family, size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scaling", action="store_true", help="replay scaling-law-v1 instead of the grid")
    options = parser.parse_args()
    (scaling if options.scaling else run)(options.output)
