# Integrating out the first price move

## Question and experiment plan

For a discretely monitored down-and-out put under geometric Brownian motion,
estimate discounted price and its first two derivatives with respect to the
initial spot, delta and gamma. The barrier is fixed in currency units. The
first check comes strictly after time zero. No dividends are paid in cash.
All inputs here are synthetic.

Compare two estimates made from exactly the same normal draws. One uses
the score of the first transition density. The other integrates out that
transition. There is no bump size or pilot fit. For the paired experiment
an independent observation is one full vector of Gaussian increments. The
conditional estimator ignores its first column. The public sampler need only
draw the remaining columns. No random draws are shared across repetitions.

Fix the following design before measuring outcomes.

* Spot 100, strike 110, annual rate 3%, dividend yield 1%, maturity one year.
  Cross barrier levels 75, 90, 98 with volatilities 10%, 25%, 50% and 4, 12,
  52, 252 equally spaced checks. Keep all 36 cases, including failures.
* For zero-based case i in that order and repetition j, use NumPy PCG64 seed
  730000 + 64i + j. Run 32 repetitions of 4,096 paths. Use the existing
  deterministic quadrature reference and retain its grid refinement change.
* Primary comparison is the median across cases of the ratio of mean within-run
  gamma variances, score divided by conditioned. Also record absolute error,
  RMSE and the count of nominal 95% normal intervals covering the reference for
  all three outputs. These pointwise intervals can fail with rare payoffs.
  Keep zero-variance runs and flag any undefined ratio.
* The comparison is per path. It excludes all timings and makes no claim about
  wall-clock speed. Each method processes the same monitoring dates, but the
  conditioned calculation also evaluates normal probabilities. Neither a
  calibration to market data nor a trading strategy is part of the experiment.

## Why the first move matters

Write s = σ√t₁ and μ = (r − q − σ²/2)t₁. Given all increments after the
first check, let Rᵢ = log(Sᵢ/S₁), including R₁ = 0. Write R for the last
return and M for their minimum. Only the independent standard normal Z in
log S₁ = log S₀ + μ + sZ remains random.

All checks survive exactly when Z > L. The terminal put pays when Z < U.

    L = (log(B/S₀) − μ − M) / s
    U = (log(K/S₀) − μ − R) / s

If U ≤ L, the contribution vanishes. Otherwise put A = B exp(R − M),
F = S₀ exp(μ + R + s²/2), and P(a,b) = Φ(b) − Φ(a). Before discounting,
the conditional price and its derivatives are

    V     = K P(L,U) − F P(L−s,U−s)
    S₀ Δ  = −F P(L−s,U−s) + (K−A) φ(L)/s
    S₀² Γ = K [φ(U)−φ(L)]/s + (K−A) L φ(L)/s²

The terminal payoff vanishes at U. At L it jumps by K−A, which gives the
second term in delta. Both endpoints move by −1/(s S₀) per unit of spot.
The ordering of L and U is independent of spot, so differentiating again
does not introduce another switching surface.

Equivalently, hold the first log price fixed while differentiating its
Gaussian density. Its first and second derivatives divided by the density are

    Z / (s S₀)      and      (Z² − 1 − sZ) / (s S₀)².

The payoff is bounded by K. Locally in positive spot, the differentiated
densities are bounded by integrable polynomials times Gaussian envelopes.
Differentiation can pass through the integral. Multiplying the payoff by
these scores gives unbiased delta and gamma observations. Integrating each
observation over Z gives precisely the conditional formulas above. The law
of total variance therefore guarantees non-increasing population variance
for each component. That statement concerns exact arithmetic. A finite
sample ratio can still fall below one.
