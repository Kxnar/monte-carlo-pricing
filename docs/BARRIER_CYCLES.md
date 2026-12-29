# Sampling the minimum without visiting every date

This follow-up uses separate draws from the [paired first-move
experiment](FIRST_SHOCK.md). It asks whether we can get the same law of
discounted price, spot delta and spot gamma contributions for less
simulation work. Only equally spaced checks under constant-parameter GBM
are considered. The barrier stays fixed at all dates.

## Construction

The first move is integrated out as before. For the remaining n = m−1
steps, all we need are the minimum M (including the starting zero) and the
last log return R. The increments are independent, identically distributed
normals with mean μ and standard deviation s. Apply the discrete convex
minorant construction of [Abramson, Pitman, Ross and Uribe Bravo, §2,
Theorems 1 and 2](https://www.matem.unam.mx/~geronimo/articulos/4ConMinOverview.pdf#page=3).

1. With k steps remaining, choose an integer j uniformly from 1 through k.
   Subtract j from k and repeat until k reaches zero. These are the cycle
   lengths of a uniform permutation. The cycle containing the first label
   has each possible length with probability 1/k. Removing it leaves a
   uniform permutation on the other labels.
2. For each length j, draw a fresh independent Y = jμ + √j s Z. The convex
   minorant has these face increments when ordered by increasing slope Y/j.
   The walk and its minorant have the same minimum and endpoint. Negative
   slopes all precede positive ones, so we need no sort. **M is the sum of
   the negative Y's and R−M is the sum of the positive Y's.** Keeping these
   sums together preserves their dependence.
3. Feed M and R into the same first-move integral. Each independent
   permutation partition with its fresh Gaussian draws produces one
   observation. This construction preserves the joint distribution of the
   three outputs in exact arithmetic, including their variances. It does
   not recover the original path or allow arbitrary observation times.

The expected number of cycles C(n) obeys C(0) = 0 and
C(n) = 1 + (C(0) + … + C(n−1))/n. Subtraction gives C(n)−C(n−1) = 1/n,
hence C(n) = Hₙ. Per sample this costs Hₙ normal draws **and** Hₙ bounded
integer choices on average, including singleton choices. The direct
conditional method uses n normals. There is extra indexing, random integer
generation and square-root work, as well as the same normal integrals.
Worst case n cycles. This comparison counts draws, without any conversion
to elapsed time. Schedule validation is still linear in the number of dates
once per pricing call.

## Separate evaluation plan

Reuse the full 36-contract grid and deterministic references. For each
case i run 32 independent samples of 4,096 observations using NumPy PCG64
seed 830000 + 64i + j for repetition j. Record cycle counts, price, delta,
gamma, variances, absolute errors, RMSE and coverage, retaining all cases
and failures. Compare draw counts with the harmonic prediction and check
estimates against quadrature. The variance guarantee relative to sampling
the first shock relies on the law above. Empirical variance estimates from
independent streams need not agree exactly.
