# Contract grid, fixed before measurement

Measure discounted arithmetic Asian put prices at spot 100 with no dividends.
Keep the three panels separate. Give each contract equal weight.

* **Grid, absolute RMSE 0.005.** Cross strikes (60, 85, 100, 120), volatilities
  (20%, 45%, 80%), years (0.5, 2) and equally spaced fixing counts (2, 12)
  for 48 Black-Scholes contracts. Use a rate of −1% for an even sum of the
  four zero-based indices and 5% otherwise. This balances rates within each
  factor. Large volatility times square root of maturity widens the band.
  Far out of the money or with few fixings the control can leave little work
  for smoothing to save. Keep even puts worth less than the tolerance.
* **Original RMSE 0.0001.** Cross strikes (80, 100), terms (91, 365 days)
  and counts (2, 12), at 20% volatility and 3%. Round each date to the
  nearest day as in the workbench (ties to even), then divide by 365.
  This includes the README example. The wider grid uses a looser target to
  make high volatility runs feasible on one CPU.
* **Heston, RMSE 0.005.** Cases A, B and C from heston-reference-v1 at
  strikes 80 and 100, twelve monthly dates. Retain time step bias in RMSE.

Use the independent arithmetic recursion in convolution.py at defaults
(fine grid price) and the saved Heston recursion prices. Report refinement
changes as numerical error estimates. Exclude and list only refused or
nonfinite references or changes above 1% of target.

Compare the smoothed split and geometric control in float64 Python/NumPy on
one thread. Use identical streams and path construction within each pair.
Use independent normals for Black-Scholes and exact variance draws with
trapezoidal integration for Heston as in split_study. Also run **both**
Black-Scholes estimators on four independent scrambled Sobol sets per price,
using qmc.py and full Brownian PCA for both, with no special rotation or
tail widening for the split. The package's fitted Sobol control is GBM only.
Fit Cov(arithmetic put, geometric put) / Var(geometric put) once, on
65,536 separate paths for plain sampling or 32 independent set means of
the actual set size for Sobol (zero slope for zero variance). Reuse the
slope, giving the control the benefit of amortisation.

For every method try total evaluation paths 2^4 through 2^23 in ascending
powers of two. Freeze the first budget with observed RMSE at or below target
on 32 pilot prices. Use 64 fresh prices at that budget. Use root 27182818,
separating contract, sampler, fit, pilot, warm-up and holdout. No retries
for misses. Record budget exhaustion separately. Time whole prices including
known means and random number generation after a discarded warm-up, reversing
order on alternate trials. Report fitting and budget search times separately.
Use an exclusive file lock in resumable slices of about a minute, recording
one-minute load and waiting above 2.5.

Report misses by method and all budgets. Compare times only where both pass
on holdout. Per contract take the median paired wall time ratio (control
over split), then the median, linear 10th and 90th percentiles, minimum
with contract and count below one. Show each sampler separately. Also
compare the original plain split with the faster passing control per
contract, using the smaller paired ratio. List losses and failures. These
are measurements at the first passing tested budgets, with sampling noise,
not continuous optima or guarantees.
