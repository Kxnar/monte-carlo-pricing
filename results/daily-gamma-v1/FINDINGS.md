# Daily barrier gamma on 30 new contracts

Integrated cycles had lower gamma RMSE than one-step survival on **30 of
30** synthetic down-and-out puts, with no losses or ties. At matched
wall-clock cost the median ratio of survival RMSE to integrated RMSE
was **13.15×** (95% bootstrap interval **11.29–15.12**). Both methods
used the same native binary as the [earlier experiment](../cycle-gamma-v1/FINDINGS.md).

We knew the earlier 25.40× result on nine one-year contracts. We
[published the plan and runner](https://github.com/Kxnar/monte-carlo-pricing/commit/e2554ab159ca36e4f8ae601adc9b1f5aa50e296b)
before evaluating this separate panel. The six new one-year contracts
gave **40.75×**. The full-panel result includes shorter maturities,
where the advantage was smaller. Neither number estimates a universal
speedup or the time to reach a given accuracy.

## Every contract

Each cell is the ratio at a 40 ms target. Above one favours integrated
cycles. [Profiles A–F](../../docs/DAILY_GAMMA.md#contracts) vary strike,
barrier, volatility, rate and dividend yield. Every profile uses spot
100 and one check per trading day. The last column takes the median
across all six profiles at that maturity.

| Trading days | A | B | C | D | E | F | Median (95% interval) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 7.31 | 2.25 | 3.45 | 9.41 | 2.31 | 3.95 | 3.70 (3.19–4.31) |
| 63 | 9.07 | 4.77 | 11.01 | 29.37 | 4.29 | 7.46 | 8.27 (6.93–9.60) |
| 126 | 17.41 | 8.25 | 21.56 | 50.88 | 6.51 | 14.96 | 16.19 (13.80–18.90) |
| 252 | 50.72 | 39.44 | 42.05 | 71.21 | 6.46 | 15.29 | 40.75 (34.47–46.72) |
| 504 | 154.52 | 130.27 | 68.72 | 108.52 | 11.33 | 22.14 | 88.62 (72.91–104.95) |

Survival simulates every move except the analytic last one. At 504
checks it drew 503 moves per path, versus a median 3.86 for integrated
cycles, which can stop early when recovery rules out a payoff. The
median path counts per call there were 2,108 and 216,307 respectively.
The design changes maturity and number of checks together, so this
table cannot isolate their effects.

## What the median hides

| Method | Mean absolute error | Wrong sign | Nominal 95% coverage | Mean wall time |
|---|---:|---:|---:|---:|
| Integrated | 0.00006072 | 1/1,800 | 1,724/1,800 | 39.07 ms |
| Survival | 0.00173721 | 163/1,800 | 1,693/1,800 | 39.43 ms |

These are unscaled errors and counts across 60 calls per contract.
Coverage means that estimate ± 1.96 standard errors included the
reference. No reference, pilot or evaluation failed. No call returned
zero gamma or zero standard error. All calls were retained.

Two diagnostics stood out after evaluation.

* Integrated cycles still had larger absolute error in **120 of 1,800**
  adjacent pairs of independent calls. Its one sign error was on D at
  504 days. Seed 7237005 gave +3.08 × 10⁻⁶ against −6.33 × 10⁻⁶.
  Survival missed that sign 22 times in 60 calls.
* F at 504 days pays only between 99.5 and 100 at expiry, given survival.
  Reference gamma was +4.59 × 10⁻⁸. Coverage was **54/60** for integrated
  cycles and **47/60** for survival. One survival call (seed 7239102)
  contributed **30.5%** of its total squared error on this contract.
  Sixty repetitions can miss rare events and a bootstrap cannot recover
  an unseen tail.

## Checks and limits

Five timing pilots after warm-up and probe fixed each method's path
count per contract. Calls ran in balanced adjacent pairs on one pinned
logical CPU of a shared Ryzen 7 5700U. The timed public call includes
validation, random draws and reduction to gamma and standard error.
Contract creation, calibration, references and reporting are excluded.
Case mean times ranged from 33.96 to 41.72 ms.

For each contract and method multiply RMSE by √(mean elapsed / 40 ms)
before taking ratios. This assumes locally linear cost and inverse
square root error scaling. The median was **13.12×** before adjustment,
with all 30 wins intact, and **13.15×** using thread CPU time.

Forward quadrature and independently implemented backward integration
with spot bumps differed by at most 1.24 × 10⁻¹⁰ in gamma. The largest
change between backward refinements was 1.23 × 10⁻¹⁰. Using fine
backward gamma left the panel ratio unchanged to two decimals. These
checks give no rigorous bound on numerical error.

The intervals use 10,000 resamples of complete pairs within each fixed
contract, recomputing costs and errors together. They describe run
noise conditional on the pilot budgets and this machine. Secondary
intervals have no adjustment for multiple comparisons. This designed
panel tests two Monte Carlo implementations under constant-parameter
GBM. Market performance, other models and deterministic solver speed
remain untested. The earlier four-check losses still stand.

## Reproduce

[Plan](../../docs/DAILY_GAMMA.md) · [Runner](../../benchmarks/daily_gamma.py) ·
[Inputs and references](cases.csv) · [Setup](pilots.csv.gz) ·
[Evaluation](runs.csv.gz) · [Per-method errors](summary.csv) ·
[All ratios and intervals](comparisons.csv) · [Seeds and hashes](metadata.json)

On the original build, replaying all 420 setup and 3,600 evaluation
calls reproduced every gamma, standard error and work count exactly.
The [archive test](../../tests/test_daily_archive.py) allows an absolute
tolerance of 1e-10 on gamma and standard error for other builds. It
replays four calls by default and all 4,020 with the flag below.

From the checkout, the report reconstructs comparisons from saved
calls. Replay requires the native extension. For a new timed run choose
an available Linux logical CPU and a new output directory. Recalibration
changes path counts and can change estimates.

```sh
python -m pip install -e '.[reference]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.daily_gamma report results/daily-gamma-v1
MCPRICING_REPLAY_DAILY=1 python -I -m unittest discover -s tests -p test_daily_archive.py -v
python -m benchmarks.daily_gamma run --cpu 5 --output local-results/daily-gamma
```
