# How much barrier gamma precision fits in 40 ms?

[Derivation and prespecified comparison](../../docs/CYCLE_GAMMA.md) ·
[C++ kernels](../../native/barrier_gamma.hpp) · [Python API](../../mcpricing/cycle_gamma.py) ·
[All 44 cases](summary.csv) · [All 7,920 calls](runs.csv.gz)

For nine synthetic puts with 252 barrier checks, **one-step survival had
25.40 times the gamma RMSE of integrated cycles** at matched wall-clock
cost. That is the median of nine error ratios, with a 95% bootstrap
interval of **20.00–31.54**. Integrated cycles won on all nine. The two
methods got gamma's sign wrong in **84 and 5 of 540 runs**, respectively.

There are two gains here. Random cycles avoid simulating every date.
Integrating out the return on one downward cycle removes another source
of noise. Against otherwise identical cycle sampling, that second change
alone reduced daily gamma RMSE by a median factor of **5.41** (4.28–6.37)
at matched cost, despite processing fewer samples per second.

## Where it helps

Each ratio divides the baseline's root mean square error by integrated
cycles' error, after adjusting for measured time. Larger than one favours
integrated cycles. Wins count contracts with strictly lower adjusted
RMSE. The raw column skips the time adjustment.

| Grid | Checks | Survival, raw | Survival, adjusted (95% interval) | Wins | Ordinary cycles, adjusted | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Original | 4 | 1.72 | 1.72 (1.42–2.08) | 7/9 | 1.40 | 8/9 |
| Original | 12 | 2.56 | 2.64 (2.30–3.28) | 9/9 | 1.53 | 9/9 |
| Original | 52 | 10.06 | 10.16 (7.38–10.78) | 9/9 | 2.33 | 9/9 |
| Original | **252** | **25.44** | **25.40 (20.00–31.54)** | **9/9** | **5.41** | **9/9** |
| Original | All | 4.45 | 4.41 (3.94–5.15) | 34/36 | 1.69 | 35/36 |
| New | 126 | 18.08 | 18.08 (15.32–21.49) | 4/4 | 3.33 | 4/4 |
| New | 504 | 59.08 | 59.24 (48.21–72.72) | 4/4 | 5.03 | 4/4 |

The [previous experiment](../first-shock-v1/FINDINGS.md) found that
survival beat first-move integration in 29 of 36 cases at equal sample
counts. This follow-up uses fresh draws and targets **gamma alone**.
The original one-year cases were already known. The additional two-year
grid changes the strike, carry, barriers and volatilities. Its four
contracts per schedule give limited evidence about other inputs.

**Losses.** At four checks, barrier 98 and 50% volatility, survival's
adjusted RMSE was 3.56 × 10⁻⁷ versus 4.05 × 10⁻⁷ for integrated cycles.
At 25% volatility the ratio was 0.998, a near tie that flipped with the
time adjustment. Ordinary cycles also beat integrated cycles once, at
four checks, barrier 90 and 10% volatility. With so few dates, extra
integration work can outweigh the variance reduction.

## What changed

For a fixed barrier and equally spaced checks under GBM, the
[cycle construction](../../docs/BARRIER_CYCLES.md) gives the minimum
and terminal return jointly. A cycle stands for a random number of steps.
The negative cycle returns add to the minimum after the first move.
The positive returns give the recovery from that minimum.

The new estimator keeps the sign of the longest negative cycle and
averages over its possible returns, together with the first move.
Selecting by length in steps lets us use a truncated Gaussian for the
unknown return. Selecting the biggest cash loss would change that law.
Gamma only needs two values and one slope of the resulting density.
The [derivation](../../docs/CYCLE_GAMMA.md) explains why the expected
gamma is unchanged and why variance per path cannot increase in exact
arithmetic. Both cycle implementations stop when recovery makes a
positive payoff impossible.

The [survival estimator](../../docs/BARRIER_SURVIVAL.md) samples each move
conditional on staying above the barrier and differentiates the resulting
weighted payoff twice. Its C++ implementation skips redundant work far
from the barrier, updates the weight by multiplication and integrates the
last move analytically. All three kernels use the same scalar C++17 build,
Philox generator and AS 241 inverse normal.

| 252 checks | Median paths/call | Median mean time | Moves/path | Mean absolute error | Wrong sign | 95% coverage |
|---|---:|---:|---:|---:|---:|---:|
| Survival | 3,202 | 42.92 ms | 251 | 0.005929 | 84/540 | 513/540 |
| Ordinary cycles | 212,896 | 42.82 ms | 4.84 | 0.001149 | 8/540 | 511/540 |
| Integrated cycles | 137,724 | 42.94 ms | 4.84 | 0.000241 | 5/540 | 513/540 |

Moves are median case means. Each cycle move also consumes a bounded
integer choice. Coverage counts the reference inside the estimate ± 1.96
sample standard errors. Integrated cycles reduced the mean per-path
sample variance by a median factor of 31.88 against ordinary cycles at
252 checks. Timing includes all draws, schedule validation, setup,
derivatives and standard errors. No path matrix is stored.

**Near zero, the sign still fails.** All five daily sign errors for
integrated cycles came at barrier 98 and 25% volatility, with reference
gamma +0.0001292. On the new 504-check grid it missed the sign 19 times
in 240 runs. In case 43 the reference was only +0.00000588. Integrated
cycles got 10 signs wrong out of 60, survival got 20 wrong and survival's
nominal 95% intervals covered just 46 times. These examples were selected
after evaluation. No numerical failures, zero standard errors or missing
runs occurred.

## How the budget was enforced

* One logical CPU (5) on a shared Ryzen 7 5700U laptop, GCC 16.2.1, one
  thread. Each method used a warm-up, probe and five timing pilots per
  contract, then a fixed path count for 60 independent calls. Stopping
  mid-call on a clock could select paths by their cost. Cases were shuffled
  each round and the six possible orders of adjacent calls were balanced.
* The target was 40 ms. Across all cases and methods, mean calls took
  36.38–43.38 ms. All calls were retained, including interruptions.
  Evaluation totalled 335.30 wall seconds and 332.88 thread CPU seconds.
  Contract construction, reference solves, calibration and reporting are
  outside these totals.
* For each case and method multiply raw RMSE by √(mean elapsed / 40 ms).
  This assumes locally linear cost and inverse square root error scaling.
  The primary daily comparison was 25.44 before adjustment. As additional
  checks it was 25.43 using median elapsed time and 25.40 using thread
  CPU time. These are **error ratios**. No time to reach a specific
  accuracy was measured.
* The intervals resample triplets of calls within each fixed contract
  10,000 times, recomputing the time adjustment and median. They capture
  run noise conditional on calibration. They omit machine-to-machine
  variation, longer-term timing drift and uncertainty about which contracts
  to consider. Secondary intervals are unadjusted for multiple comparisons.

## Checks and reproduction

[Forward quadrature](../../mcpricing/barrier.py) and [backward Simpson
integration with spot bumps](../../benchmarks/barrier_backward.py)
disagreed on gamma by at most 5.18 × 10⁻¹¹ across the 44 contracts.
The maximum change between backward refinements was 4.22 × 10⁻¹⁰.
These are diagnostics. Using the backward values left the primary ratio
unchanged to two decimals. For one-dimensional contracts a deterministic
solver is itself a practical choice. This study only compares three
Monte Carlo implementations on synthetic inputs.

[Tests](../../tests/test_cycle_gamma.py) replay fixed random draws,
numerically integrate the omitted return through the earlier first-move
estimator and check survival against finite differences of the existing
delta. [Archive tests](../../tests/test_cycle_archive.py) reconstruct
path budgets and summaries and replay six long-schedule calls.

From the checkout, build the optional extension and select an available
logical CPU on Linux for a new run. Reading the archive requires only the
Python package and NumPy.

```sh
python -m pip install -e '.[reference]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.cycle_report results/cycle-gamma-v1
python -I -m unittest discover -s tests -v
python -m benchmarks.cycle_gamma --cpu 5 --output local-results/cycle-gamma
python -m benchmarks.cycle_report local-results/cycle-gamma
```

[Metadata](metadata.json) records seeds, source and output hashes and
hardware. [Cases](cases.csv) contains contract inputs and references.
[Setup calls](pilots.csv.gz) include warm-up and probe as repetitions 0
and 1. [Evaluation calls](runs.csv.gz) retain execution order and work
counts. [Summary](summary.csv) gives errors, variance, budget and coverage
per contract. [Comparisons](comparisons.csv) includes all group intervals.
A fresh calibration can change sample counts and estimates.
