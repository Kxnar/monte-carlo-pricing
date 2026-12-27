# A simple smile beat Heston on the more volatile day

[Rotate the surface](https://kxnar.github.io/monte-carlo-pricing/demo/surface/v1.html) · [Ten new dates and a jump model](../btc-surface-v2/FINDINGS.md) · [Frozen plan](PLAN.md) · [Checks and all six fits](checks.json)

I fitted five Heston parameters separately to two BTCUSDT option chains.
On 18 August the quadratic had about a third of Heston's error. On 15 August
Heston won on error but the quadratic put more prices inside the spread.
**Neither Heston fit met the target** of at most three volatility points of
error with at least half the predictions inside the bid–ask range.

| August 2023 | Training / withheld | Flat | Quadratic | Heston |
|---|---:|---:|---:|---:|
| 15, calm | 32 / 12 | 12.05 (0/12) | 8.95 (5/12) | 5.77 (2/12) |
| 18, stressed | 41 / 14 | 11.60 (2/14) | 2.30 (4/14) | 7.12 (2/14) |

Entries are unweighted RMSE against withheld mid-price implied volatility,
in percentage points, with counts inside the spread. Holding out strikes
tests interpolation and extrapolation on the same day. These are small
samples from two selected mornings, with no test of future prices.

## The same Asian put

The put pays the positive part of 100 minus the average of four weekly
observations. I kept spot at 100 and rates and carry at zero, changing
only the volatility model. Units are USDT per 100 of underlying.

| Day | Flat IV | Flat price | Heston price | Difference |
|---|---:|---:|---:|---:|
| 15 | 39.74% | 3.00531 | 2.57760 | −0.42771 |
| 18 | 47.72% | 3.60817 | 3.55966 | −0.04850 |

I used the existing deterministic Black–Scholes recursion and Heston
smoothed split with 65,536 paths per run, exact variance transitions and
trapezoidal integration. Increasing the steps per week from 4 to 16 to 64
gave 2.577605, 2.577600, 2.577603 and 3.559626, 3.559629, 3.559664.
Final sampling standard errors were 0.000007 and 0.000013. Neither covers
time discretisation, parameter uncertainty or model choice. There are no
Asian quotes here to establish which valuation is closer to market.

## What went into each fit?

I used the hour labelled 12 in Binance Vision's end-of-hour summaries.
The high/low ranges of the first twelve hourly BTCUSDT spot bars were 0.36%
and 2.58%. These labels describe those mornings only.

I treated the [European contracts](https://www.binance.com/en/support/announcement/detail/4b1ce508219949bebb536542e777446d)
as [USDT settled](https://www.binance.com/en/support/faq/detail/374321c9317c473480243365298b8706).
I assumed noon UTC valuation and 08:00 UTC expiry. A terminal index
approximates the [settlement average](https://www.binance.com/en/support/faq/detail/acc50814eb0f4beba3799643d8b7a0d4)
over the last 30 minutes. At a zero USDT discount rate, the median of
strike plus call mid minus put mid across training pairs estimates the
forward for each expiry. This absorbs basis into the forwards. Hour labels
do not establish simultaneous executable prices or rule out stale books.

I set aside every fourth strike starting at the third within each expiry,
including both calls and puts, before computing forwards. The [filters](PLAN.md)
reduced 92 and 82 listed strike-expiry pairs to 44 and 55. On the first
date 13 were too short, 2 had no usable out-of-the-money leg, 20 were
outside the wings, 3 too wide and 10 in thin expiries. The second lost
3 to unusable legs, 23 to wings and 1 to width.

I inverted out-of-the-money premium mids and each side separately. All
three fits use the same squared IV loss weighted by inverse squared half
spread with a one-point floor. The quadratic has one intercept per expiry
and two shared terms in log strike over forward divided by square-root
time. It has six coefficients on the first day, eight on the second.
It is a descriptive benchmark with no arbitrage constraints.

| Day | Initial variance | Mean reversion | Long-run variance | Vol of vol | Correlation |
|---|---:|---:|---:|---:|---:|
| 15 | 0.13686 | 9.9422 | 0.17170 | 4.000 | +0.1222 |
| 18 | 0.26488 | 10.7004 | 0.21174 | 4.000 | −0.0969 |

Within each day, all three starting points agreed to within 0.0011
in every parameter. Across days initial variance nearly doubled and
correlation changed sign. **Vol of vol hit its upper bound both times.**
Agreement between starts cannot establish identification or a global
optimum. Both fits allow variance to reach zero. I kept the bounds fixed.
The largest grouped miss was in short-dated downside options on the 18th,
with a mean absolute error of 12.87 points across six observations.

## Checks

* QuantLib's analytic Heston engine repriced all 99 selected vanilla
  observations. Maximum absolute gap from the batched Lewis integral
  was below 2 × 10⁻¹⁵ in forward units. To preserve fractional days on a
  one-year QuantLib clock, multiply initial and long-run variance, mean
  reversion and vol of vol by the year fraction, leaving correlation fixed.
  This checks implementation agreement, not market accuracy.
* I generated 78 independent-engine premiums across six expiries with
  parameters (0.16, 2, 0.25, 0.8, −0.45). The maximum relative parameter
  error was below 10⁻⁹ without noise. Uniform IV errors within ±0.6 points
  approximate the observed median half widths of 0.46 and 0.69 points.
  Across three seeds the largest parameter errors were 2.66%, 9.90%
  and 3.63%. Mean reversion moved most in the worst run. These synthetic
  tests do not reproduce stale or correlated quotes.
* At 71 log strikes from −0.35 to 0.35 and 27 or 29 tenors I found no
  violations of call bounds, strike slopes in [−1, 0], convexity or
  calendar monotonicity in forward-normalised prices at fixed moneyness
  (tolerance 10⁻⁸). This is a finite grid check of Heston only.

## Reproduce

From the repository root with Python 3.14, NumPy 2.5.5, SciPy 1.18.1 and
QuantLib 1.43, after reviewing the terms below, run

```sh
python -m pip install '.[reference]'
python -m benchmarks.btc_surface local-results/books local-results/surface
python -I -m unittest discover -s tests -p 'test_btc_surface.py'
```

The [script](../../benchmarks/btc_surface.py) verifies [four hashes](archives.sha256)
before parsing. Compare the generated checks.json and surface.js to the
saved files allowing for floating point and solver differences. The chart
shows the smooth fitted model on a regular grid. Its six disjoint error
groups per date use all selected observations, split at 60 days and ±0.08
log moneyness. Each contains at least five observations. These descriptive
groups were added after scoring and do not affect the holdout test.

## Data and reuse

I chose aggregate publication. [Binance Vision](https://data.binance.vision/)
[terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)
and [FAQ 15–16](https://github.com/binance/binance-public-data/blob/master/FAQ.md)
allow free, non-commercial educational charts and aggregate statistics.
The raw books stay local. The page contains no strike-level market IVs,
quotes, individual residuals or live feed. I found no clear public-display
permission in [Deribit's terms, §4.6](https://statics.deribit.com/files/TermsofServiceDeribit.pdf)
or for embedding exchange quotes from a visitor's browser. The open
[Dryad example](https://doi.org/10.5061/dryad.prr4xgxjg) used simulations.

Credit **Binance Vision** for the inputs. The transformed research results,
model chart data and screenshot are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The repository's MIT licence covers the independent code. No endorsement is implied.
