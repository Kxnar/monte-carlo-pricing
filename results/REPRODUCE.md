# Reproducing the Asian put studies

Run from the repository root with Python 3.10 or later. The recorded study used Python 3.14.6, NumPy 2.5.4 and SciPy 1.18.1. Use a fresh virtual environment. A non-editable install leaves the checkout free of compiled modules for the NumPy benchmarks.

```sh
python -m pip install '.[reference]' matplotlib
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## Check the published numbers

These commands read the recorded statistics, replay the Heston pilots and independently check coverage. The six compressed frontier files contain individual estimates because the tests recompute RMSE and median time at every budget. The other studies keep summary tables.

```sh
python benchmarks/split_study.py table --output results/scaling-law-v1
python benchmarks/split_study.py table --output results/split-v1
python benchmarks/frontier.py targets --output results/frontier-v1
python benchmarks/heston_diagnostics.py
python benchmarks/contract_grid_report.py
python benchmarks/contract_grid_v2_report.py
```

The coverage diagnostic uses 2,048 independent child seeds of `SeedSequence([127431, 0])`. The split and frontier experiments derive separate streams from the root seed, contract, method and run identifiers. The held-out CSV records prices and standard errors for the two budgets in `matched_accuracy.py`, using frontier runs 23000 through 23031 and root seed 20261229.

## Regenerate the experiments

Use empty output directories. These full grids can take hours. The reference study uses root seed 20261225 for its simulation check. The grid refinement itself is deterministic.

```sh
for case in A B C D; do
    python benchmarks/heston_reference.py --case "$case" --output local-results/references
    python benchmarks/heston_reference.py --case "$case" --grid-step --output local-results/references
done
```

The following simulations use the checked-in reference prices and root seed 20261228. The plotting command uses Matplotlib with a headless backend.

```sh
python benchmarks/split_study.py law --output local-results/scaling
for stage in variance band bias coverage; do
    python benchmarks/split_study.py "$stage" --output local-results/split
done
python benchmarks/split_figures.py --law local-results/scaling --split local-results/split
```

The large-budget Heston C diagnostic uses frontier run 734, independent of the timing grid. It prints only the price and sampling standard error.

```sh
python -c "import sys; sys.path.insert(0, 'benchmarks'); from frontier import estimate; print(estimate('C-100', 'geometric', 40632049, 734)[:2])"
```

## Contract grid

The [plan](contract-grid-v1/PLAN.md) fixes the cases, targets and pilot rule.
To rebuild the two tables, contract details and figure from the recorded runs,
use the first command below. The second runs the experiment again on Unix.
Give other benchmark processes the same lock file. The runner waits above
a one-minute load of 2.5 and resumes from the individual calls saved in its
output directory. Use the thread settings above.

```sh
python benchmarks/contract_grid_report.py --csv contracts.csv --figure grid.png
python benchmarks/contract_grid.py --output local-results/grid --lock local-results/bench.lock
python benchmarks/contract_grid_report.py --input local-results/grid/runs.json.xz
```

The record contains the root seed, source hashes and all contracts. For each
method, `pilots` follows the path ladder from 16 upward. Each trial stores
price, elapsed nanoseconds and load at the start. In `fits` the first field
is the coefficient. The last fitted coefficient applies to `holdout`.
Timings vary by machine. Small numerical differences can change which
budget passes.

## Contract grid v2

The [second plan](contract-grid-v2/PLAN.md) adds 24 previously unseen puts.
The first command below rebuilds the tables, CSV and figure from the saved
runs. The remaining commands rerun profiling, paired checks and the grid
on Unix. Use the thread settings above and share one lock file with other
benchmarks. Use an empty directory for a fresh run. The grid can resume
from the same directory with the same source and environment.

```sh
python benchmarks/contract_grid_v2_report.py --csv v2.csv --figure v2.png
d=local-results/grid-v2
mkdir -p "$d"
for stage in profile compare; do
    python benchmarks/grid_profile.py "$stage" --output "$d/$stage.json" --lock local-results/bench.lock
    xz "$d/$stage.json"
done
python benchmarks/contract_grid_v2.py --output "$d" --lock local-results/bench.lock
python benchmarks/contract_grid_v2_report.py --folder "$d"
```

The price and fit rows follow the v1 format. Setup rows contain nanoseconds
and one-minute load. The rule selects one of the recorded splits for each
contract. Its price is never rerun. In the profile, each function's time
includes callees. In the paired checks, each pair stores original and
prepared calls in that order regardless of execution order.

## Timing on a quiet machine

Root seed 20261229. The paired benchmark uses runs 31000 through 31031 after a warm-up. It withholds the speed comparison if either observed RMSE exceeds 0.0001. New frontier runs fit only the controls in use and record recursion refusals separately. They cannot reproduce the historical wall times.

```sh
python benchmarks/matched_accuracy.py --output local-results/matched.json
python benchmarks/frontier.py run --output local-results/frontier
python benchmarks/split_figures.py --frontier local-results/frontier
```

[Original SHA-256 checksums](original.sha256) identify the original uncompressed JSON files before reduction. They include machine metadata, and some include timings. A fresh run should be compared numerically. Its byte hashes will differ. [Distributed checksums](distributed.sha256) cover the summaries, held-out prices and compressed records in this checkout.

```sh
sha256sum -c results/distributed.sha256
```
