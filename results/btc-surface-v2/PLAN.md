# Can a smile fitted this morning still describe tomorrow's quotes?

I used 15 and 18 August 2023 for development. I checked the names of
available archives before choosing the dates below. I have not fitted or
scored these ten chains. This commit fixes the [runner](../../benchmarks/btc_surface_v2.py)
and [models](../../benchmarks/btc_models.py) as well as the plan.

## Dates and split

Use Binance Vision BTCUSDT, 2023, on 10–11 June, 21–22 June, 15–16 July,
2–3 September and 16–17 October. I chose pairs to include quiet weekends
and large moves. Label each morning by the first twelve UTC spot bars'
high/low minus one. Call up to 1% calm, 2% or more stressed and the rest
intermediate. Keep every date regardless of label or result.

Use [v1's protocol](../btc-surface-v1/PLAN.md) unchanged for each noon
snapshot. Hold out both sides at positions 3, 7, 11, … in each expiry's
sorted list before filtering or estimating forwards. Fit on the remaining
eligible strikes only. Score all eligible holdouts, including extrapolations.
Repeat on the second day of each pair with the previous day's fit frozen,
using today's training forwards and remaining maturities. This tests the
persistence of the IV surface conditional on updated forwards. A contract
held out today may have been in yesterday's training sample.

## Models and decision

* Keep the v1 constant, quadratic and Heston fits, weights, starts and bounds.
  Add linear interpolation of training mid IV in log strike over forward,
  with constant wings. Interpolate these smiles and the quadratic intercept
  linearly in tenor, extending endpoints flat.
* Primary candidate for the surface is raw SVI per expiry, in log
  moneyness divided by square root of time. Minimise v1's weighted loss
  with weak shape regularisation and penalties for negative density and
  calendar crossings on 141 log strikes from −0.35 to 0.35. Fit shortest
  first, take the better of two starts and interpolate total variance in
  time. Extend endpoint IVs flat. Check call bounds, strike slopes,
  convexity and calendar monotonicity on a separate 71 × 25 grid over
  the same width at equally spaced square roots of time, tolerance 10⁻⁸.
  These are finite checks. Report violations even if the fit scores well.
* Primary candidate for paths is Bates. Add independent compensated
  Poisson jumps to Heston. Fit annual intensity in [0,25], Gaussian log
  jump mean in [−0.35,0.35] and standard deviation in [0.01,0.45].
  Pair the three v1 starts with (1,−0.1,0.15), (6,0,0.08) and (3,0.08,0.2).
  Choose by training loss alone. Keep every start's loss and solver status.
* Keep v1's daily target for every model and for overnight scores.
  Require at least 8 held strikes, unweighted IV RMSE at most 3 percentage
  points and at least half inside the bid–ask range. Count thin days as
  failures. Suppress statistics for fewer than five. Report each model's
  pass count and pooled RMSE, weighting each held observation equally.
  For a consistent same-day result require 8 of 10 passes and lower pooled
  RMSE than the quadratic and linear benchmarks. For persistence require
  4 of 5 passes and the same pooled comparison on frozen fits. Also report
  pooled MAE below the forward with less than 60 days left.

## Pricing checks

Compare Heston and Bates vanilla premiums against QuantLib on all selected
strikes (absolute tolerance 10⁻⁷ in forward units). Check zero intensity
against Heston and recover all eight parameters on 90 synthetic QuantLib
premiums (maximum relative parameter error below 10⁻⁵ without noise).
Repeat with independent uniform ±0.6 point noise, seeds 71, 72, 73.

Reprice v1's arithmetic Asian put at spot and strike 100, zero carry, four
weekly observations, using flat, Heston and Bates. Use 65,536 paths, seed
2026, an analytic geometric control and nested 4, 16 and 64 variance steps
per week. Report finest prices and sampling errors separately from grid
changes. SVI by itself supplies no joint law across observation dates.

Keep archives outside the checkout. Publish aggregate results and smooth
model grids only. Credit Binance Vision under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
