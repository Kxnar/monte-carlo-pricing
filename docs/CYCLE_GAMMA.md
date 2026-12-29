# Integrating a downward cycle for discrete barrier gamma

## Question and estimator

For the synthetic, equally spaced GBM down-and-out put in
[FIRST_SHOCK.md](FIRST_SHOCK.md), estimate the discounted second derivative
with respect to starting spot S, holding the barrier B fixed. How much
precision does a **gamma-only** call buy in a fixed time? The earlier
[experiment](../results/first-shock-v1/FINDINGS.md) compared equal path
counts. We have seen that grid's results, including the survival wins.

Use [permutation cycles](BARRIER_CYCLES.md) for all steps after the first.
One independent observation uses one partition and independent normal
returns for its cycles. Among cycles with negative return, pick the one
with largest **length in steps** j, breaking ties by first drawn. Forget
its return but retain its sign. Given all lengths and signs and the other
returns, the omitted return Y is still N(jμ, js²) conditioned on Y < 0.
Choosing by the size of the loss would invalidate this argument.

Write M for the sum of the remaining negative returns, R for the sum of
the positive ones, μ and s for one log step's mean and standard deviation.
The first return D is independent N(μ, s²). Set X = D + Y, or X = D if
no cycle was selected. The minimum log price is log S + M + X and the
terminal log price adds R. Set

    l = log(B/S) − M       d = log(K/B) − R       u = l + d.

If d ≤ 0 return zero. Otherwise the conditional price before discount is
the integral from l to u of (K − S exp(M + R + t)) g(t) dt, where g is
the density of X. Differentiate twice in log spot and subtract the first
derivative to obtain the spot gamma contribution

    exp(−rT) [ K (g(u) − g(l)) − (K − B exp(R)) g′(l) ] / S².

The terminal payoff vanishes at u. Its jump at l gives the g′ term.
Only endpoint densities are needed. For j > 0 the untruncated Y given
D + Y = t has mean jt/(j+1) and variance s²j/(j+1). Hence with

    b = s √(j+1)                z = (t − (j+1)μ)/b
    a = −√j t/b                 p = Φ(−√j μ/s)

we have

    g(t)  = φ(z) Φ(a) / (b p)
    g′(t) = −φ(z) [z Φ(a) + √j φ(a)] / (b² p).

For j = 0 use the ordinary N(μ, s²) density. The unmodified cycle
estimator always uses that density and includes every negative return
in M. In exact arithmetic, this new gamma contribution is the conditional
expectation of the old one. The bounded payoff times the first normal
density score has finite second moment, so conditioning and differentiation
are justified as in FIRST_SHOCK.md. The mean is unchanged and population
variance cannot increase. The computation still draws the selected move
to learn its sign. Extra density work can cost more than the variance saved.

## Protocol fixed before measuring

* Compare integrated cycles, ordinary cycles and differentiated
  [one-step survival](BARRIER_SURVIVAL.md) with analytic final step.
  All three are single-threaded scalar C++17 in the same extension with
  the same Philox and AS 241 inverse normal. Use the existing survival
  convention below −9 standard deviations, skipping redundant work there.
  Allow early exit when the positive cycle sum makes a payoff impossible.
  No pricing parameters, clipping levels or estimator choices fitted on
  evaluation runs. Independent streams for all methods.
* Repeat **all 36** previously studied cases in their original order with
  new seeds. Also report a separate new grid of eight contracts. Use spot
  100, strike 104, annual rate 1%, yield 2%, maturity two years, crossing
  B in (82, 97), volatility in (0.15, 0.35), and checks in (126, 504),
  last index fastest. Use the archived forward gamma for the first grid,
  and the same forward solver and two backward checks for the new one.
  Retain forward refinement and backward disagreement. No exclusions.
* Run on one pinned logical CPU with OPENBLAS_NUM_THREADS=1 and
  OMP_NUM_THREADS=1. Measure elapsed time around a public call, including
  schedule validation, initialization, RNG, all simulation and reduction
  to gamma and standard error. Exclude constructing contracts, reference
  solves, warm-up, timing calibration and reporting. Record thread CPU
  time as a diagnostic. Record the number of draws actually used.
* Target **40 ms per call**. For each case and method warm up, size a
  pilot call from a timing probe, then freeze a path count from the median
  throughput of five pilot calls. Never stop on elapsed time within an
  evaluation call, since cycle cost depends on the sampled returns.
  Keep pilot timings. Use seeds 2100000 + 1000i + 100k + j for setup and
  3100000 + 1000i + 100k + j for evaluation, for case i and method k
  (integrated, ordinary, survival), indexed from zero. Use 60 independent
  repetitions j per case. Shuffle cases each round and balance the six
  orders of adjacent method calls in blocks of six rounds per case with
  PCG64 seed 4100000. Keep slow calls, zeros and failed cases. Report
  failures explicitly and suppress aggregates for incomplete groups.
* Primary statistic is the **median across the nine original 252-check
  cases** of survival RMSE divided by integrated-cycle RMSE after scaling
  each RMSE by √(mean elapsed time / 40 ms). This uses the 1/√n Monte
  Carlo scaling at locally linear cost. Also report raw RMSE, actual
  timings, absolute errors, pointwise coverage (estimate ± 1.96 SE),
  wrong signs, sample variance, zero-SE runs, other schedules, both
  grids separately and the ordinary-cycle comparison. Report 95%
  percentile bootstrap intervals for median ratios by resampling complete
  adjacent triplets within each fixed case 10,000 times with PCG64 seed
  5100000. These intervals address run noise, conditional on calibration
  and this machine, without adjustment for secondary comparisons. They
  cannot measure generalization to real contracts or other hardware.

## Calling the native estimator

Build the optional C++17 extension as in the project README.

```python
from mcpricing.barrier import DownAndOutPut
from mcpricing.cycle_gamma import estimate_spot_gamma
from mcpricing.gbm import GBM

model = GBM(100., .03, .01, .25)
put = DownAndOutPut(110., 90., tuple(i / 252 for i in range(1, 253)), 1.)
for method in ("integrated", "cycles", "survival"):
    print(estimate_spot_gamma(model, put, n_paths=10000, seed=42, method=method))
```

The scalar double-precision kernels target ordinary scales. They require
1e−5 ≤ s ≤ 1, |μ|√m/s ≤ 6, log(K/B) ≥ 0.02s and representable positive
discounted K/S². This avoids tiny step sizes, very improbable selected
signs and near-coincident barrier and strike in the survival integral.
Endpoint subtraction can still lose relative accuracy for tiny realized
payoff bands. Survival multiplies weights directly, skips conditioning
below −9 standard deviations and returns zero for a terminal band wholly
below −40. Extremely small weights and density terms can underflow.
There is no claim of exact floating-point unbiasedness.

Each path starts a separate Philox4x32-10 counter with the path number in
the low half and block number in the high half, keyed by the 64-bit seed.
A uniform uses the midpoints of 2⁵² equal bins. Each bounded integer uses
a 32-bit multiply and rejection, including the singleton choice. Counts
refer to words consumed, excluding unused words in the final block of
each path. A single monitoring date uses the analytic answer, with zero
draws and zero independent samples.
