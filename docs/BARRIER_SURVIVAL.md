# Does first-move integration beat conditioning at every check?

A lower variance than the first-step score leaves open the choice between
two conditional estimators. This **follow-up** was designed after observing
the [paired grid](FIRST_SHOCK.md), before measuring survival gamma. Compare
the first-move estimator with a second derivative of the repository's
one-step survival estimator with analytic final step. Use the same discrete
payoff, spot derivatives, 36 cases, reference values, 32 runs per case and
4,096 paths per run. Use fresh PCG64 seeds 1030000 + 64i + j for survival.
Reuse the recorded first-move results. This comparison is unpaired.

Record mean sample variance, mean absolute error, RMSE, wrong signs,
zeros and nominal 95% coverage for price, delta and gamma, including
failures. Compare gamma RMSE wins across cases and within each monitoring
frequency. There is no selection or tuning. The budget counts independent
observations. Each survival observation needs m−1 uniforms, m−1 truncated
Gaussian quantiles, propagation of two derivatives and one final Gaussian
integral. This can be expensive compared with ordinary normal draws.
No timing claim follows from the path count.

## Derivatives

Work under the same GBM model. Write x for the current log price and w
for the accumulated log survival probability. Primes mean derivatives with
respect to the original spot. Thus x starts at log S with x′ = 1/S,
x″ = −1/S². Start w and its derivatives at zero. At each date except the
last, let μ, s be the mean and standard deviation of that log increment.
For a uniform u, set

    a = (log B − x − μ)/s       Φ(−z) = u Φ(−a)
    λ = φ(a)/Φ(−a)             c = dz/da = u φ(a)/φ(z).

Under the conditional transition x + μ + sz the barrier is survived.
Multiplying by Φ(−a) restores its original probability. Repeating this
identity and integrating out the terminal payoff gives the price. Since
λ′(a) = λ(λ−a) and dc/da = c(zc−a), the simultaneous updates are

    w  ← w + log Φ(−a)              x  ← x + μ + sz
    w′ ← w′ + λ x′/s                x′ ← (1−c)x′
    w″ ← w″ + λ x″/s − λ(λ−a)(x′/s)²
    x″ ← (1−c)x″ + c(zc−a)(x′)²/s.

For the undiscounted final-step value h(x), multiply the following by
exp(w−rT) to get the three observations

    h
    hₓ x′ + h w′
    hₓₓ (x′)² + hₓ (x″ + 2x′w′) + h (w″ + (w′)²).

The last integral smooths the terminal jump and kink. For fixed positive
step sizes, x stays above log B, so a is bounded above, survival is bounded
away from zero and λ is bounded. The increasing inverse Mills ratio gives
0 ≤ c = λ(a)/λ(z) ≤ 1. The conditional quantile z lies between the
untruncated quantile and the quantile for the largest possible a. These
bounds have all finite moments under a uniform draw. Across finitely many
steps this bounds the first two derivatives locally by integrable functions
of the uniforms. Thus pathwise differentiation is valid in exact arithmetic.
The numerical implementation inherits the existing inverse normal, tail
cutoffs and final-step evaluation. Fixed-uniform differences of the existing
estimator check the derivative implementation independently.
