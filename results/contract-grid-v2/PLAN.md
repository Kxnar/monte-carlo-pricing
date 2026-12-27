# Contract grid v2, fixed before profiling or running the study

The 48 grid and eight tight Black-Scholes puts have already been seen in
[v1](../contract-grid-v1/PLAN.md). Keep these two panels as development
checks. The primary test is **24 new puts**, N01 to N24, spot 100, no
dividends, equally spaced fixings, absolute price RMSE target 0.005.

Generate a Latin hypercube with NumPy default_rng(31415926). For each input
in order, draw a fresh column (rng.permutation(24) + rng.random(24)) / 24.
Map columns linearly to strike [60,120), volatility [0.2,0.8), years
[0.5,2), rate [−0.01,0.05) and fixing count [2,13), flooring only the last.
No redraws. Use the term directly as the final date.

## First measure and remove repeated work

Profile v1 on G01, G23 and T8 at 16, 64, 256 and 1,024 paths before changes.
Compare old and prepared code on identical draws with alternating order,
including both controls. Report preparation separately. Keep the estimator,
normal draws, six quadrature nodes, Newton tolerance and precision. Require
absolute price differences no larger than 1e−10 on the same draws, allowing
for regrouped float64 sums and products (one millionth of the tight target).
Check the rotated variant against the package implementation. Freeze code
before running new contracts.

## Methods and score

Rerun all four v1 methods. Add the package Sobol split with conditional PCA,
one fewer normal and up to two coordinates widened by 1.3. Test this simple
rule fixed from the two kinds of losses in v1. Use ordinary MC split at
σ√T below 0.8 and the rotated Sobol split otherwise. The rule knows only
volatility and term. Score it against the MC and Sobol controls separately.
Count wins against both among contracts where all three pass. No switching
controls or splits after seeing errors or times. Also compare MC against MC
split and Sobol against each Sobol split separately.

Use root 16180339, the [v1 budget and reference rules](../contract-grid-v1/PLAN.md)
and the same 0.005 and 0.0001 targets for G and T. Fit each control separately
from budget selection. Choose the first power of two from 16 through 2^23
passing on 32 pilots. Use 64 fresh trials, no retries. Keep common streams
within each sampler. Compare repeated prices with contract setup amortised
for every method. Report setup, fitting and budget search costs separately.
Use single-threaded NumPy, the shared lock, one-minute slices and wait above
a one-minute load of 2.5. Reverse order each trial.

For each panel report misses and exhausted budgets, losses, worst contract,
median, 10th and 90th percentiles of median paired control/split time ratios
on passing pairs. List any reference exclusions. Publish the new panel in
the README whatever the outcome.
