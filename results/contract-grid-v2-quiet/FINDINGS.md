# Repeating the pricing times on a quiet laptop

**The fitted Sobol control took a median 3.63 times as long as the split rule
for repeat pricing** on the 20 of 24 new puts where both met the 0.005
RMSE target in [v2](../contract-grid-v2/FINDINGS.md). The 95% timing
interval was 3.59 to 3.68. Both 3.63 and the published 3.61 round to 3.6.

| New puts, repeat pricing | Published | Quiet run |
|---|---:|---:|
| Rule faster than fitted Sobol when both passed | 20/20 | 20/20 |
| Median Sobol time / rule time | 3.61 | 3.63 |
| Smallest ratio, N15 | 1.96 | 1.96 |
| Rule faster than both fitted controls when all three passed | 15/15 | 15/15 |

This is a timing check. We kept v2's budgets, slopes, seeds, method choices
and accuracy results. **The rule still missed N01, N09 and N10.** The Sobol
control missed N23. The ordinary Monte Carlo (MC) control missed N08, N11,
N13, N16, N20 and N23. We timed all five methods on all 80 contracts,
including failures. Only pairs that passed in v2 count in the comparisons.

## Where the result moved

* For repeat pricing on N15, the rule took 1.02 ms and the Sobol control
  2.01 ms. Individual ratios moved even though none crossed one on the new
  panel. N12 fell from 5.34 to 3.53 and N16 rose from 4.90 to 6.06.
* For a single price including fresh setup, with the published slope
  available, the rule still won all 20 Sobol comparisons and all 15
  three-way comparisons. The median Sobol ratio rose to 5.34. The
  smallest was 1.34 on N06. Setup includes constructing Sobol tables and
  rotations for the methods that need them. The rule used ordinary MC on
  19 of the 24 new puts.
* Across all five published comparisons, no repeat-price win became a loss.
  On the previously seen grid G26 changed from a loss to a win against
  the MC control (0.941 to 1.048). G37 changed from a loss to a win for
  the full-path Sobol split against its control (0.984 to 1.014).
  The rule still lost to MC on G01, G02, G05, G13 and G14. Adding setup
  to the quiet repeat comparison made the rule slower on G25 and G26 too.

## Results by cost

The [contract rows](ratios.csv) give the published pass flags, the original
ratio where available and all three quiet ratios with 95% intervals. Filter
on `comparable=True` to compare times at matched accuracy. Other rows
describe workloads that did not both pass.

* **Repeat** reuses a prepared contract and the fitted slope.
* **With setup** adds the time to prepare a new instance to its first price,
  using the saved slope. Imports and shared library tables are warm.
* **With setup and fit** also charges one separately timed fit at the
  selected budget using v2's fit seed. This sum estimates the cost without
  an available slope. The fit result never changes the price inputs.

All rows exclude budget search. N denotes the 24 new puts, G the 48
previously seen grid puts and T the eight tighter-target puts. Faster
counts refer to the rule. Each ratio is the median of 64 paired control
times divided by the corresponding split times. The table summarises
these contract ratios. ID identifies the minimum.

| Panel | Control | Cost | Faster / comparable | Median [95%] | Minimum [95%] | ID |
|---|---|---|---:|---:|---:|---|
| N | MC | Repeat | 15 / 15 | 15.4 [15.3, 15.5] | 2.85 [2.79, 2.88] | N24 |
| N | MC | With setup | 15 / 15 | 7.22 [7.17, 7.3] | 1.73 [1.67, 1.74] | N24 |
| N | MC | With setup and fit | 15 / 15 | 35.4 [35.2, 35.7] | 11.1 [11, 11.2] | N06 |
| N | Sobol | Repeat | 20 / 20 | 3.63 [3.59, 3.68] | 1.96 [1.96, 1.97] | N15 |
| N | Sobol | With setup | 20 / 20 | 5.34 [5.29, 5.39] | 1.34 [1.32, 1.36] | N06 |
| N | Sobol | With setup and fit | 20 / 20 | 16.6 [16.5, 17.3] | 6.07 [6.05, 6.2] | N06 |
| G | MC | Repeat | 33 / 38 | 15.6 [15.3, 15.9] | 0.61 [0.586, 0.646] | G02 |
| G | MC | With setup | 31 / 38 | 8.29 [8.25, 8.4] | 0.601 [0.578, 0.62] | G13 |
| G | MC | With setup and fit | 38 / 38 | 54.8 [54.4, 55.6] | 16.2 [16.1, 16.6] | G21 |
| G | Sobol | Repeat | 43 / 43 | 3.24 [3.22, 3.27] | 1.41 [1.4, 1.42] | G43 |
| G | Sobol | With setup | 43 / 43 | 5.65 [5.59, 5.77] | 1.85 [1.83, 1.87] | G12 |
| G | Sobol | With setup and fit | 43 / 43 | 14.5 [14.5, 15] | 7.14 [7.01, 7.26] | G11 |
| T | MC | Repeat | 4 / 4 | 217 [216, 220] | 3.94 [3.88, 4] | T1 |
| T | MC | With setup | 4 / 4 | 171 [170, 176] | 2.27 [2.21, 2.3] | T1 |
| T | MC | With setup and fit | 4 / 4 | 178 [177, 183] | 17 [16.9, 17.5] | T1 |
| T | Sobol | Repeat | 5 / 5 | 9.47 [9.35, 9.79] | 5.94 [5.88, 5.99] | T1 |
| T | Sobol | With setup | 5 / 5 | 8.77 [8.62, 8.88] | 7.03 [6.86, 7.13] | T1 |
| T | Sobol | With setup and fit | 5 / 5 | 50.1 [48.7, 55.9] | 26.1 [26, 27] | T1 |

## Did the new input check add cost?

We separately paired the timed source with main at `0b91b5b` on N01, N07,
N13 and N19, chosen by ID before timing. All five methods ran on each.
The [paired revision results](revisions.csv) use **main time divided by
original time**, so a number above one means main was slower.

The [wide-band check](../../mcpricing/prepared.py) runs during setup.
For the ordinary MC split, median setup on main took 32 to 37 µs more
across the four puts. The median paired setup ratios were 1.39 to 1.53.
The full-path Sobol split took 1.02 to 1.03 times as long to set up and
the rotated split 1.06 to 1.13 times as long.

Repeat pricing does not call that check. The ordinary split's paired
repeat ratios ranged from 0.950 to 0.998. The rotated split was 1.7% to
4.7% slower on all four in point estimates, with intervals above one on
N01 and N13. Even unchanged control code showed timing differences.
These measurements compare revisions and do not isolate the cost of a
single instruction. The main comparison above uses only the original code.

## Measurement and reproduction

* [Plan](PLAN.md) fixed before timing. The original code at `2c8e4ab`
  matched every source hash in the [v2 record](../contract-grid-v2/runs.json.xz).
  A clone with only the squash can use `2e02404` after the same hash check.
  We used Python 3.13.13, NumPy 2.5.5, one thread, Linux and a Ryzen 7 5700U
  on mains, pinned to CPU 14 on physical core 7. The governor stayed on
  `performance` at the start and end. We did not change it.
* On 27 December 2026 the laptop's one-minute load was 0.28 to 0.63 for
  120 seconds before the 07:45:39 UTC start. The exclusive lock covered
  timing through 07:56:29. Load during recorded calls ranged from 0.35 to
  1.71 with a median of 1.27 for the grid. The running benchmark itself
  contributes to load. The readings cannot establish that the laptop
  was otherwise idle. An earlier attempt stopped on a recording error
  before completing a contract. We discarded it and repeated the quiet wait.
* After a warm-up, method order reversed on alternate trials. The separate
  revision check also alternated which revision came first. We resampled
  32 adjacent forward/reverse pairs with replacement within each contract
  10,000 times. The intervals use the 2.5th and 97.5th percentiles of
  the resulting statistics. They describe timing variation on this fixed
  panel, not uncertainty in accuracy, budget choice or other contracts.
  Longer changes in machine speed can affect more than one pair.
* The [raw timings](timings.json.xz) store nanoseconds and one-minute load
  before each call. Rows follow trial order. The revision pairs store
  original then main, regardless of execution order. The file includes
  column labels and the pre-run load samples.

Rebuild the tables and CSV files from the recorded data with NumPy.

```sh
python benchmarks/quiet_report.py --output local-results/quiet-report
```

To repeat the timing on Linux, use a fresh directory, a shared lock file
and an available logical CPU. The runner needs mains and CPU governor
readings from sysfs, plus the two revisions in the local Git history.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p local-results
python benchmarks/quiet_grid.py --cpu 14 --lock local-results/bench.lock --output local-results/quiet
python benchmarks/quiet_report.py --folder local-results/quiet --output local-results/quiet-report
```
