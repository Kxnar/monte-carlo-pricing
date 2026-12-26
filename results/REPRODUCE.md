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
