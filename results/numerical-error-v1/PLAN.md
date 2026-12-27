# Conditional integration study

Freeze before sampling, against ce636c1. Measure only the discounted conditional
remainder of a spot-100 arithmetic Asian put. Keep the known part, return moments
and random numbers fixed within each comparison. No parameter tuning or
discarding failures.

## Panel

Use NumPy PCG64 seed 408031. Draw 32 independent rows, in row order, with
uniform log volatility from 0.00001 to 2, uniform carry from -0.15 to 0.15
(rate equals carry, dividend zero), uniform log years from 1/3650 to 8,
uniform log strike from 25 to 400 and a uniform choice of 2, 4, 12, 52 or
252 equally spaced positive dates ending at maturity. Independently use
PCG64 seeded by [408031, one-based row number] for each 4,096-path block,
in split_study.draw order. Append in this order

* two dates, eight years, 5% carry, K = 100 exp(0.303), volatilities
  0.00001, 0.0001, 0.0002, 0.0005, 0.001, 0.0011, 0.0015 and 0.005.
  Include the known six-node failure even though the screen rejects it.
* The Cartesian product of 2 and 252 dates, 1/3650 and 8 years,
  volatility 0.00001 and 2, strike 25, 100 and 400, zero carry.
* Twelve monthly dates at the six zero-rate volatilities in scaling-law-v1,
  strike 100. Also Heston C at strikes 80, 100 and 120 and C with rho
  set to -0.99999 and +0.99999 at strike 100, one exact variance transition
  per fixing as in split_study. No GBM screen for Heston.

## Checks and decision

Independently reconstruct the projection and boundaries. Complete the square
and use normal probabilities at >= 40 decimal digits on the first 16 paths
per case and the worst path for each method. Cross-check against a separately
written direct integration of the payoff against the normal density, with
an independent boundary search and short panels covering the density.
Require agreement to 1e-10 + 1e-11 times the absolute discounted reference,
or stop and investigate. Use the checked direct integration on every path.
Record the maximum disagreement. Inject errors in each side in tests.

Compare the unscreened NumPy six-node kernel (including its tail branch)
and a float64 CDF implementation on identical paths. Count integrand or
special-function evaluations after boundary search, reporting root work
separately. Record nonfinite results, negative estimates and exceptions.
Report absolute path errors (median, maximum and index), signed mean error,
mean absolute error and ratios of maximum and absolute mean error to the
reference sample SD divided by sqrt(N), on prefixes N = 256, 1,024 and
4,096 as in split-v1. Mark zero SE undefined. Ratios near zero variance are
unstable. Rank the five worst cases by absolute 4,096-path mean error.
These are paired sample differences, not population bias estimates.

Flag a case if any prefix has absolute mean error above max(1e-10, 1% of
its SE), any path misses by more than 1e-6 price units (1% of the tight
grid target), or evaluation fails. Tabulate GBM screen versus flags,
including false alarms on this sample. Count the fallback to a sampled
payoff as a conditional discrepancy even when it is unbiased.

Replace the price rule only if the float64 formula clears every case, is
finite and nonnegative on every path without clipping, improves the worst
mean error, and uses no more scalar exp and normal CDF evaluations combined
than the six-node rule in aggregate after solving the boundary. Otherwise
retain prices and screens and offer an opt-in paired numerical discrepancy
separate from sampling SE. Neither diagnostic covers time steps, Greeks,
known-part errors or missed rare paths.

Replay all three split methods on all v2 held-out seeds at their frozen
budgets. Compare original prices to archive (1e-10), and recompute RMSEs and
pass decisions with the diagnostic alternative on identical draws. Report
any moves, including rounding changes. Check the archived Heston diagnostics
and scaling-law table as well. No new timings or changes to archived data.
