# Daily barrier gamma validation plan

Does the [integrated estimator](CYCLE_GAMMA.md) still have lower typical
gamma RMSE at equal cost away from the nine previously studied one-year
puts? Freeze this plan, runner and analysis before solving or simulating
any of these cases. The previous results are known. This is a designed
stress panel, with no claim that its contracts are drawn from a market.

## Contracts

Use spot 100 and observations at j/252 years for j = 1 through m,
including maturity. Cross **m = 21, 63, 126, 252, 504** in that order
with these six profiles, profile index varying fastest. No time-zero
check, rebates or discrete dividends. Rates and yields are annual and
continuously compounded. The barrier stays fixed under spot changes.

| Profile | Strike | Barrier | Volatility | Rate | Yield | Feature |
|---|---:|---:|---:|---:|---:|---|
| A | 86 | 72 | 14% | 4.5% | 0% | Rare short-term payoff |
| B | 100 | 65 | 16% | 1% | 2% | At the money, remote barrier |
| C | 115 | 78 | 22% | 3% | 1% | In the money |
| D | 96 | 91 | 28% | 2% | 4.5% | Negative carry |
| E | 106 | 99 | 40% | 0% | 3% | Close to knockout |
| F | 100 | 99.5 | 55% | 5% | 1% | Narrow payoff band |

Use the same native gamma-only implementations as in commit 309261e.
Method 0 integrates the longest negative cycle and the first return.
Method 1 differentiates one-step survival with analytic final step.
One independent path contributes one conditional gamma in either method.
Change neither algorithm nor its numerical thresholds.

## Fixed budget and streams

* On one pinned Linux logical CPU, set OMP_NUM_THREADS and
  OPENBLAS_NUM_THREADS to 1. Time the entire public call, including
  validation, RNG, simulation, gamma and standard error. Exclude contract
  construction, references, calibration and reporting. Keep thread CPU
  time too. Use the earlier **40 ms** wall target.
* Separately per case and method, warm up and probe with 8,192 paths
  for integrated or max(256, floor(65536/m)) for survival. Use the
  probe to size five equal pilots. Use their median time to size all
  evaluation calls. Both updates round paths × target / elapsed to
  the nearest integer, at least two. On any failed setup call in a
  stage keep that stage's path count. Never stop a path batch on time.
* Use distinct Philox keys base + 1000i + 100k + j for case i, method k
  and repetition j, all zero-based. Setup base 6210000, j = 0 through 6
  (warm-up, probe, five pilots). Evaluation base 7210000, **60 calls**
  per method and contract. With PCG64 seed 8210000 shuffle cases each
  round. Run methods adjacently, randomly choose the first method per
  case in even rounds and reverse it in the following odd round.

## Scoring and failure rules

* Use the refined forward survival-density quadrature for gamma. Record
  its refinement diagnostic and two independent backward price recursions
  with five-point spot differences (64 points per step standard deviation
  at bump 0.04, then 128 at 0.02). Flag a reference if either the absolute
  fine forward/backward gamma difference or the change in backward gamma
  exceeds 1e-8. Repeat the primary calculation with fine backward gamma
  as a sensitivity check.
* **Primary** statistic is the median across all 30 cases of survival
  RMSE divided by integrated RMSE, each multiplied before division by
  sqrt(mean elapsed / 40 ms). This assumes locally linear cost and
  inverse square root Monte Carlo error scaling. Above one favours
  integrated. Also report raw and thread-time ratios, strict wins,
  ties and losses, per-maturity and individual comparisons, errors,
  mean absolute error, bias, estimated path variance, wrong signs
  (strictly opposite), zeros, zero standard errors and coverage
  (reference within estimate ± 1.96 standard errors).
* Use 10,000 bootstrap draws with PCG64 seed 9210000, resampling whole
  adjacent evaluation pairs with replacement within each case. Recompute
  errors and mean times together, then take the 2.5th and 97.5th
  percentiles of the median ratios. Contracts and pilot counts stay
  fixed. Secondary intervals are descriptive, with no multiplicity
  adjustment. This cannot account for unseen tails or machine changes.
* Never trim slow or extreme calls, replace seeds or exclude rare cases.
  Report the largest single call's share of total squared error per
  method and contract. Keep every zero and zero-SE call. Record failures
  and suppress comparisons involving failed setup, evaluation or
  references, flagged references or undefined denominators. Compute no
  reduced-panel substitute for a missing aggregate.
