# A precise estimate of the wrong hedge

[Interactive example](https://kxnar.github.io/monte-carlo-pricing/demo/barrier/) · [Plan](PLAN.md) · [All 192 contracts](../../demo/barrier/data.js)

A one-year put on a stock worth 100 pays 110 minus the final price if
that price is between 98 and 110. Outside that interval it pays nothing.
The barrier is checked only at maturity. Volatility is 25%, the risk-free
rate 3% and the dividend yield 1%.

**The naïve delta converges to −0.180621. The exact delta is +0.005093.**
To offset the local spot exposure of one long put, these imply buying
0.181 shares and selling 0.005 shares respectively. The example was picked
because the signs disagree. It is not a random draw from a market.

| Samples | Naïve delta | Estimated standard error |
|---:|---:|---:|
| 256 | −0.204681 | 0.025407 |
| 4,096 | −0.188930 | 0.006150 |
| 65,536 | −0.180867 | 0.001511 |
| 1,048,576 | −0.180876 | 0.000378 |

The last estimate is 492 estimated standard errors below the exact delta.
These nested samples share a seed. Standard errors describe noise about
the estimator's own mean. The ±1.96 SE bars are pointwise normal
approximations, with no simultaneous coverage guarantee.

## Why the sign flips

With a fixed normal draw under Black–Scholes, the terminal price moves
proportionally to spot. On a path that already pays, a spot increase
cuts the payout. Almost every individual draw is away from the boundary,
so differentiating that draw sees only the negative contribution.

But a small rise in spot also moves some paths across 98, from zero
payoff to nearly 12. The probability of crossing shrinks in proportion
to the bump. Dividing by that bump leaves a finite term.

Write B for barrier, K for strike and P for a vanilla put. With one check,
the price equals P(K) − P(B) − (K−B) times a unit cash-or-nothing put at B.
The first two terms contribute the naïve delta. Differentiating the digital
adds

    exp(−rT) (K−B) φ(d₂(B)) / (S₀ σ √T) = +0.185714
    d₂(B) = [log(S₀/B) + (r−q−σ²/2) T] / (σ √T).

Here φ is the standard normal density. Two independent calculations check
the example. The library evaluates the truncated lognormal formula. A
separate adaptive integral over terminal prices from B to K differentiates
the density using its score, z/(S₀ σ √T), where z is the standardised log
return. It gives +0.005092914791, while integrating the path derivative
gives −0.180620807942. Bumping spot by ±0.001 in the integrated price gives
+0.005092914796.

The bias is well known. See [Haugh, §2](https://www.columbia.edu/~mh2078/MonteCarlo/MCS_Greeks.pdf#page=5)
on interchanging expectation and differentiation, [Glasserman and Staum](https://business.columbia.edu/sites/default/files-efs/pubfiles/4311/one-step_survival.pdf)
on conditioning, and [Gerstner, Harrach and Roth](https://arxiv.org/abs/1804.03975)
on barrier sensitivities. This study adds the sign map, repeated comparisons
and interactive replay using the repository's existing estimators.

## How often did the hedge point the wrong way?

I changed the barrier, volatility and number of checks, leaving the other
inputs fixed. The expected naïve sign was wrong on **35 of 96** contracts
with one check and **62 of 96** with four. These fractions describe the
chosen grid. They are sensitive to how closely the barrier approaches spot.

Each column below covers 96 contracts × 32 runs, with 4,096 samples per
run. Counts in parentheses are intervals lying entirely on the wrong side
of zero. A zero estimate is a separate outcome. None occurred.

| Estimator | One check, wrong signs | Delta RMSE | Quarterly, wrong signs | Delta RMSE |
|---|---:|---:|---:|---:|
| Naïve pathwise | 1,120 (1,120) | 0.24819 | 1,984 (1,984) | 0.24533 |
| Central difference | 472 (13) | 0.01326 | 71 (3) | 0.01255 |
| Likelihood ratio | 5 (0) | 0.00784 | 44 (1) | 0.01495 |
| One-step survival | 39 (2) | 0.00318 | 17 (0) | 0.00454 |
| Survival with last step integrated | 0 (0) | 0 | 9 (0) | 0.00319 |

Error magnitude and sign answer different questions. With one check the
likelihood ratio made fewer sign errors than one-step survival despite
larger pooled RMSE. The nearest reference to zero was +0.000422. A tiny
miss there can flip direction without moving the price much.

The central difference reuses random draws across spot bumps. It can miss
crossings or retain finite-bump bias. An independent pilot selected a fixed
spot bump of 1.6 for the opening contract. The likelihood ratio differentiates
the path density. One-step survival samples above the barrier and differentiates
the survival weight and conditional path. Integrating the last step removes
all randomness in the one-check case. Its zero error there is a closed-form
identity. Equal sample counts do not imply equal computational work.

For quarterly monitoring the deterministic reference propagates the
surviving density and its derivative by quadrature. Across the grid the
largest change under refinement was 2.25 × 10⁻¹². Central spot bumps of
0.001 differed from reference deltas by at most 2.06 × 10⁻⁹. Barrier bumps
of the same size checked the omitted term −(B/S₀) ∂V/∂B to 2.74 × 10⁻⁹.
This identity holds because the survival indicator depends on B/S₀.

## Reproduce

From a checkout with the reference dependencies installed, run

```sh
python -m benchmarks.barrier_sign replay.js
python -I -m unittest discover -s tests -p 'test_barrier_sign.py'
```

The [script](../../benchmarks/barrier_sign.py) uses NumPy's default generator.
For zero-based grid row j the pilot seed is 10000+j and the 32 simulation
seeds start at 20000+32j. Methods share seed labels within a run but consume
randomness differently. The slider uses seed 314159 and the frozen pilot.
The output is also the demo input. Each score lists opposite signs, zeros,
intervals wholly on the wrong side and RMSE. The methods follow the table
order. The recorded run used Python 3.14, NumPy 2.5.5 and SciPy 1.18.1.
