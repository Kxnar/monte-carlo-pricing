# Can five Heston parameters explain the BTC option chain?

Fixed before calibration. I checked archive availability, fields, bid/ask counts
and spot ranges first. These are two deliberately contrasting examples, not
random dates or a prediction exercise.

* Binance Vision BTCUSDT EOHSummary, hour 12 on 15 and 18 August 2023.
  The first twelve UTC hourly spot bars span 0.36% and 2.58% (high/low − 1).
  Treat the hour label as noon UTC and expiry as 08:00 UTC, ACT/365.
  Model European USDT payoffs at terminal index, ignoring the final index
  averaging window and fees. Set the discount rate to zero.
* Split each expiry's distinct listed strikes in ascending order **before**
  looking at prices. Withhold positions 3, 7, 11, … (one-based), both sides.
  Require finite, positive, strictly ordered bid and ask, positive sizes,
  5–365 days left and at least three training call/put pairs. Infer each
  forward by median K + call mid − put mid on those pairs only.
* Take the OTM leg (call at equality). Require |log(K/F)| ≤ 0.35,
  spread ≤ 60% of mid and both prices strictly inside Black bounds at
  1% and 300% volatility. Keep expiries with at least four usable training
  strikes. No holdout-dependent screening of maturities. Report exclusions.
* Fit to Black implied vols of mids. Minimise squared IV errors divided
  by squared half bid/ask IV widths (floor one vol point). Compare with
  one constant IV and expiry intercepts plus shared linear and quadratic
  terms in log(K/F)/sqrt(T), same weights and training set.
* Bounded least squares in (v0, kappa, theta, xi, rho), bounds
  (0.005, 0.1, 0.005, 0.05, −0.95) to (2, 20, 2, 4, 0.95).
  Start at (0.09, 1, 0.25, 0.5, −0.5), (0.25, 4, 0.16, 1, 0)
  and (0.49, 10, 0.36, 2, 0.5). Select by training loss alone.
* A good fit needs at least eight withheld observations per date,
  held-out IV RMSE ≤ 3 percentage points and at least half inside the
  spread. Rank by unweighted held-out IV RMSE. Count every miss.
* Check vanilla prices with QuantLib, discrete strike slopes, convexity
  and calendar monotonicity at fixed forward moneyness. Test parameter
  recovery on a known surface with and without seeded bid/ask noise.
* Reprice the same hypothetical ATM Asian put (spot and strike 100, four
  weekly observations, zero carry) under each day's flat and Heston fits.
  Refine the variance steps and report simulation uncertainty separately.
  This isolates the volatility assumption. No Asian market quotes are used.

[Binance Vision terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)
and [FAQ 15–16](https://github.com/binance/binance-public-data/blob/master/FAQ.md)
allow free non-commercial educational charts and research statistics.
Publish rounded chart coordinates and derived results only, no underlying
files. Binance Vision derivatives here are [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
