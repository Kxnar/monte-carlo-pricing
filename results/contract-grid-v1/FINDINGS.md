# How often is the smoothed split faster?

At a price RMSE target of 0.005, the smoothed split with ordinary Monte Carlo
beat the fastest passing geometric control on **26 of 48 Black-Scholes puts**.
It lost on 15 and missed the target on seven. Among the 41 comparisons where
both sides passed, the median ratio of control time to split time was **2.57**.
Giving both methods scrambled Sobol points changed the result. The split was
slower in 26 of 36 passing comparisons, with a median ratio of **0.853**.

![Control time divided by split time on 48 Black-Scholes puts. Two-year puts at 80% volatility usually favour the Sobol control over the ordinary split.](grid.png)

## Reading the comparison

The [plan](PLAN.md) was committed before the first timing. At spot 100, the
grid crosses four strikes, three volatilities, two maturities and two fixing
counts. Rates alternate between −1% and 5%. The other panels cover eight
puts with 91 or 365 days to maturity at the original 0.0001 target and six one-year
[Heston puts](../heston-reference-v1/FINDINGS.md) at 0.005. The grid uses a
looser absolute target to keep high volatility cases feasible. G01, G02 and
G04 are worth less than 0.005, so even a zero estimate would pass there.

**MC** compares the fitted geometric put control and smoothed split using
ordinary Monte Carlo. **Sobol** compares them using randomised quasi-Monte
Carlo. **Best vs MC split** gives the ordinary split the harder comparison.
For each contract we take the smaller time ratio among controls that passed
on holdout. This choice uses hindsight. A user choosing a control in advance
would not know which one passes or runs faster.

Each ratio is the median of 64 paired wall time ratios at frozen budgets.
A ratio below one favours the control. P10 and P90 are percentiles across
passing contracts, with linear interpolation. The second table counts
contracts that missed on holdout and sums separate pilot costs over each
panel. MC and Sobol in that table refer to the controls.

| Panel | Comparison | Both pass | P10 | Median | P90 | Worst (ratio) | Split slower |
|---|---|---:|---:|---:|---:|---:|---:|
| Grid | MC | 33/48 | 0.499 | 5.97 | 31 | G01 (0.404) | 8 |
| Grid | Sobol | 36/48 | 0.663 | 0.853 | 1.93 | G02 (0.595) | 26 |
| Grid | Best vs MC split | 41/48 | 0.263 | 2.57 | 4.23 | G23 (0.132) | 15 |
| Tight | MC | 4/8 | 33.9 | 157 | 502 | T2 (0.377) | 1 |
| Tight | Sobol | 7/8 | 1.31 | 3.21 | 15.6 | T1 (1.08) | 0 |
| Tight | Best vs MC split | 7/8 | 3.64 | 7.27 | 74.5 | T2 (0.377) | 1 |
| Heston | MC | 5/6 | 0.965 | 1.4 | 2.24 | A-80 (0.724) | 1 |

| Panel | Method | No budget | Holdout misses | Fitting (s) | Budget search (s) |
|---|---|---:|---:|---:|---:|
| Grid | MC | 0 | 10/48 | 0.734 | 94.087 |
| Grid | split | 0 | 7/48 | 0.000 | 12.468 |
| Grid | Sobol | 0 | 7/48 | 2.838 | 13.912 |
| Grid | Sobol split | 0 | 5/48 | 0.000 | 8.884 |
| Tight | MC | 0 | 3/8 | 0.116 | 134.619 |
| Tight | split | 0 | 1/8 | 0.000 | 0.398 |
| Tight | Sobol | 0 | 1/8 | 1.682 | 7.743 |
| Tight | Sobol split | 0 | 0/8 | 0.000 | 1.361 |
| Heston | MC | 0 | 1/6 | 0.491 | 14.221 |
| Heston | split | 0 | 0/6 | 0.000 | 3.579 |

## Where the split lost

* In eight six-month cases (G01, G02, G05, G06, G13, G14, G25, G37) the
  split reached the target with the minimum 16 paths. Computing the
  conditional integral still took longer than pricing with the MC control.
* Seven two-year puts at 80% volatility (G11, G23, G24, G35, G36, G47, G48)
  favoured the Sobol control over the MC split. **G23 was the worst** at
  strike 85, two fixings and a −1% rate. The MC split took 19.0 ms for
  65,536 paths (RMSE 0.00352). The Sobol control took 2.50 ms for 8,192
  paths (RMSE 0.00275). The split took 7.6 times as long. The MC control
  missed at 0.00603. With Sobol on both sides the ratio was 0.970.
* On the tighter panel T2 (strike 80, 91 days, twelve fixings) favoured the
  MC control. Both methods used 16 paths. Under Heston the split lost to the
  MC control on A-80. The control missed on B-80.

The [contract table](contracts.csv) lists every budget selected, slope,
pilot and held-out RMSE, miss, median time and paired ratio. The figure
shows both like-for-like comparisons and the best passing control. A dash
means at least one side failed. No comparison counts a miss as a win.

## Returning to the monthly example

The [earlier measurement](../frontier-v1/FINDINGS.md) used four million
control paths and 1,024 split paths at strike 100, 20% volatility, one year
and 3% interest. It reported a paired ratio of 948 at those fixed budgets,
including a fresh coefficient fit per control price.

On that same contract (T8), the MC control missed 0.0001 in the pilot
at 2,097,152 paths and passed at 4,194,304. The pilot selected 512 paths
for the MC split. Its RMSE went from 0.0000922 in the pilot to 0.000111
on holdout. The control passed at 0.0000716. We kept the miss and report
no ratio for this pair. With Sobol sampling, both passed. The fitted
control used 32,768 paths and the split 256, with a paired ratio of 14.5.

## Measurement and limits

* For each method and contract we doubled total paths from 16, stopping
  at the first budget with RMSE at or below target on 32 pilot prices.
  All found a budget. We used 64 independent new trials at that budget.
  RMSE is the square root of the mean squared difference from the
  deterministic price, including bias. These finite samples make the
  cutoff noisy, especially for rare payoffs. The budgets are the first
  passing powers of two, with no finer search.
* We fitted each control on a separate stream and reused the coefficient
  across trials. MC uses 65,536 paths. Sobol fits across 32 scrambled set
  means at each set size. Each Sobol price averages four independent sets.
  Using full Brownian principal components for both methods leaves out the
  special rotation and wider tails available to the Sobol split. We paired
  the random streams within each sampler and used the same path generator.
  Heston uses exact monthly variance draws with trapezoidal integration for
  both methods. The package's fitted Sobol control only supports Black-Scholes.
* Times include known means, random numbers and pricing. Each method had
  a discarded warm-up. The order reversed on alternate trials. Fitting
  and budget search appear separately above, so ratios describe repeat
  pricing with a known budget and slope. Search itself uses a reference
  price. This procedure measures performance on test cases where that
  price is available.
* The independent [arithmetic recursions](../../docs/REFERENCE_PRICES.md)
  gave maximum refinement changes of 7.49 × 10⁻¹³ for Black-Scholes
  (including Greeks) and 2.69 × 10⁻⁸ for Heston (price). These are
  convergence checks, not rigorous bounds. No contract was excluded.
* Ryzen 7 5700U, Linux, Python 3.13.13, NumPy 2.5.5, float64, one thread.
  The one-minute load at the start of each recorded call ranged from
  1.12 to 2.12, median 1.64. After G05 we changed how the runner waits
  for a quiet machine, keeping the shared lock while load falls so other
  jobs can pause. The first five records were retained unchanged. The raw file gives the
  initial runner hash in `prior_runner` and the later hash in `source`.

[Individual trials and source hashes](runs.json.xz) · [Reproduce the tables and figure](../REPRODUCE.md#contract-grid)
