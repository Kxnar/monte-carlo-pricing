# How often does Monte Carlo get the sign of gamma wrong?

[Try all 36 contracts](https://kxnar.github.io/monte-carlo-pricing/demo/barrier/gamma.html) ·
[Paired experiment plan and derivation](../../docs/FIRST_SHOCK.md) ·
[All estimates](runs.csv.gz) · [Case results](summary.csv)

Gamma is the change in an option's delta per unit change in spot. In the
opening example, a put with 52 barrier checks has gamma **+0.02336**. The
likelihood-ratio estimate came out negative in **16 of 32 runs**. Yet 31
of its 32 nominal 95% intervals covered the reference. The intervals were
usually wide enough to include either sign. On the same paths, integrating
out the first price move gave **zero wrong signs** and cut root mean square
error (RMSE) from 0.12535 to 0.00327. This example was selected after the
run to illustrate the difference between coverage and precision.

Across all 36 contracts, the **median ratio of per-path gamma variances
was 17.11×**, score divided by first-move integration. Gamma RMSE fell on
all 36. A stronger estimator that conditions on survival at every simulated
step then beat first-move integration on RMSE in **29 of 36** cases.
Each method had the same sample count. Their computational costs differ.

## What was measured

A one-year put pays the positive part of 110 minus the terminal price
provided the stock stayed strictly above the barrier on every check,
including maturity. Spot starts at 100. The annual risk-free rate is 3%
and the dividend yield is 1%. This synthetic GBM grid crosses three
barriers (75, 90, 98), three volatilities (10%, 25%, 50%) and four
equally spaced schedules. The opening example uses barrier 75 and 10%
volatility. Nothing is monitored between dates.

Each method used 32 runs of 4,096 independent observations per contract.
The paired experiment used 4,718,592 path vectors in total. The score
multiplies the discounted payoff by a derivative of the first transition
density. The other estimator keeps the later returns and integrates over
all first moves that leave a positive payoff. This conditional expectation
removes one source of noise. For the score, the second derivative weight
contains a factor inversely proportional to the first time step.

| Checks | Median gamma variance ratio | Score wrong | First move wrong | Cycles wrong | Survival wrong |
|---:|---:|---:|---:|---:|---:|
| 4 | 10.37× | 5 | 0 | 0 | 0 |
| 12 | 16.25× | 21 | 1 | 1 | 0 |
| 52 | 16.13× | 77 | 6 | 8 | 2 |
| 252 | 31.94× | 122 | 52 | 59 | 54 |
| **All** | **17.11×** | **225** | **59** | **68** | **56** |

Each schedule has 288 runs. Wrong means a strictly opposite sign to the
reference. The sign counts are descriptive. The prespecified primary
statistic divides the two means of the 32 within-run sample variances
in each case, then takes the median of those 36 ratios. The range was
5.51× to 3,642×. Both extremes had barrier 75, with 50% volatility and
four checks at the low end and 10% volatility and 252 checks at the high
end. A paired bootstrap gave 2.5th and 97.5th percentiles of **15.75× and
18.65×**. It resampled the 32 paired runs within each fixed contract
10,000 times. This measures simulation noise for this grid. It says
nothing about the distribution of contracts in a market.

### Absolute error and interval coverage

The table pools all 1,152 runs per method, giving every contract equal
weight. Each entry shows mean absolute error, RMSE and the number of runs
where the reference fell within the estimate ± 1.96 sample standard errors.
The intervals are pointwise normal approximations.

| Method | Price MAE / RMSE / covered | Delta MAE / RMSE / covered | Gamma MAE / RMSE / covered |
|---|---:|---:|---:|
| Score | 0.05422 / 0.08346 / 1,089 | 0.02710 / 0.06588 / 1,105 | 0.03226 / 0.11887 / 1,089 |
| First move | 0.04048 / 0.06671 / 1,094 | 0.00515 / 0.00935 / 1,098 | 0.00260 / 0.00778 / 1,090 |
| Cycles | 0.04077 / 0.06711 / 1,093 | 0.00503 / 0.00907 / 1,099 | 0.00263 / 0.00738 / 1,088 |
| Survival | 0.03551 / 0.06186 / 1,091 | 0.00434 / 0.00845 / 1,099 | 0.00252 / 0.00725 / 1,084 |

The median per-contract ratio of score to first-move gamma RMSE was
4.22×. The pooled errors above are more sensitive to a few very noisy
cases. The corresponding median variance ratios for price and delta were
2.19× and 9.37×. First-move delta RMSE was lower on all 36 contracts.
Price RMSE increased in three cases, all with barrier 75, volatility 10%
and at least 12 checks. Lower population variance allows a worse finite
run. No case, seed or zero-payoff path was dropped. No run had zero
sample variance or an undefined variance ratio.

### Where a lower variance still failed

At barrier 98, volatility 25% and 252 checks, reference gamma was only
+0.0001292. Integrating the first move reduced variance by 18.58× but
still gave 10 wrong signs in 32 runs. **Three intervals lay entirely
below zero.** For example, run 32 gave −0.004011 ± 0.002642. Survival
had lower RMSE (0.001092 versus 0.001741) yet more wrong signs (15).
With volatility raised to 50%, just 9.56 of 4,096 paths paid on average
in the score simulation. A small number of large contributions can
dominate a run. The per-case coverage counts are noisy with 32 runs.

## What each observation costs

* **Score** uses m normals for m checks. The paired **first move** method
  ignores the first draw. Used on its own it needs m−1 normals plus a
  truncated lognormal integral. One check is deterministic.
* **[Random cycles](../../docs/BARRIER_CYCLES.md)** sample the minimum
  and terminal return together without visiting each check. For equal
  steps, the law of the first-move observation is preserved. The expected
  number of normal draws is the harmonic sum Hₘ₋₁, with one additional
  bounded integer choice per draw. At 252 checks the measured means were
  **6.103 normals and 6.103 integer choices** per sample, against 6.105
  predicted and 251 normals for direct simulation. Across the grid the
  sampler used 18,254,718 normals and as many integer choices. It incurs
  indexing and square-root work, and still evaluates the integral.
* **[One-step survival](../../docs/BARRIER_SURVIVAL.md)** uses m−1
  uniforms, m−1 truncated Gaussian quantiles and a final-step integral.
  It propagates both spot derivatives of the log price and log weight.
  This comparison was planned after seeing the paired results. Survival
  had lower gamma RMSE in 8 of 9 cases at each of 4, 12 and 52 checks,
  then 5 of 9 at 252 checks. The median ratio of first-move to survival
  RMSE fell from 2.25× at four checks to 1.07× at 252.

Cycles and survival each used fresh streams. Their comparisons are
unpaired. No timing was collected. Neither draw counts nor variance
ratios establish wall-clock speed. For these one-dimensional contracts,
deterministic integration is itself a practical alternative.

The cycle construction follows [Abramson, Pitman, Ross and Uribe Bravo,
§2](https://www.matem.unam.mx/~geronimo/articulos/4ConMinOverview.pdf#page=3).
For survival conditioning see [Glasserman and Staum](https://business.columbia.edu/sites/default/files-efs/pubfiles/4311/one-step_survival.pdf)
and for pathwise derivatives see [Gerstner, Harrach and Roth](https://arxiv.org/abs/1804.03975).

## Numerical checks

The [forward reference](../../mcpricing/barrier.py) propagates surviving
density and derivatives on a Gauss–Legendre grid, then integrates the
last move analytically. Refining the grid changed its outputs by at most
3.01 × 10⁻¹¹, including vega. A [second solver](../../benchmarks/barrier_backward.py)
works backwards from the payoff with Simpson panels, zero-padded FFT
convolutions and five spot valuations. The barrier and strike are panel
boundaries. The fine check uses at least 128 intervals per one-step
standard deviation and spot spacing 0.02, versus 64 and 0.04 on the
coarse check. It uses neither the score nor the analytic final step.

| Quantity | Largest absolute backward refinement change | Largest absolute difference from forward reference |
|---|---:|---:|
| Price | 4.68 × 10⁻⁹ | 3.25 × 10⁻¹⁰ |
| Delta | 1.45 × 10⁻⁹ | 9.66 × 10⁻¹¹ |
| Gamma | 4.22 × 10⁻¹⁰ | 5.18 × 10⁻¹¹ |

These are diagnostics, without a rigorous error bound. The backward
grid and kernels truncate Gaussian tails. The first-move code uses
12-node quadrature when the payoff interval is narrower than 0.02 normal
standard deviations. It uses a density integral for very small first
steps and inverse Mills ratios in the remote tail. Negative subnormal
price differences are rounded to zero. No negative conditional price was
returned in the paired grid. Tests check direct integration over the
first stock price, a nearly coincident strike and barrier, extreme scales,
the cycle law on all four-step coin walks and survival derivatives on
fixed uniforms.

A [60-digit calculation](../../benchmarks/barrier_precision.py) rebuilt
the first-price bounds from multiplicative stock factors and numerically
differentiated the conditional price. It checked 336 paths selected from
the first repetition of every case, including extrema of the three
outputs and paths close to the zero-width and quadrature thresholds.
Largest absolute differences were 1.55 × 10⁻¹³ for price, 1.44 × 10⁻¹³
for delta and 3.39 × 10⁻¹³ for gamma. This targeted audit only covers
the selected first-move observations. It does not establish relative
accuracy near zero or validate the survival quantile implementation.

## Reproduce

Run from the checkout with the reference dependencies. The recorded runs
used Python 3.13.13 and NumPy 2.5.5. The precision check used mpmath
1.3.0. Use new output directories.

```sh
python -m pip install -e '.[reference]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.first_shock --read results/first-shock-v1
python -m benchmarks.first_shock --output local-results/first
python -m benchmarks.barrier_survival --output local-results/survival
python -m benchmarks.barrier_precision
python -m benchmarks.gamma_replay local-results/gamma-data.js
python -I -m unittest discover -s tests -v
```

[Cases](cases.csv) records the references, grid changes and contract order.
[Metadata](metadata.json) and [survival metadata](../first-shock-survival-v1/metadata.json)
give source and output hashes, parameters and PCG64 seeds. Cases and
repetitions are zero-based. In the [paired records](runs.csv.gz) and
[survival records](../first-shock-survival-v1/runs.csv.gz), each row
contains estimates and per-observation sample variances. Divide a variance
by 4,096 and take its square root for the standard error. The survival
runner uses the archived references. Its [summary](../first-shock-survival-v1/summary.csv)
retains all cases. The offline replay reads a compact export from both
archives. Its eight-significant-digit rounding preserves every sign and
coverage count here.
