# When does the delta give the wrong hedge?

The opening contract is a known counterexample, selected before this
experiment. Score a wider grid and keep every result, including near-zero
deltas. No changes to the library or the existing estimator definitions.

* Spot 100, strike 110, one year, rates 3%, dividend yield 1%. Knock out
  at or below the barrier at maturity only, or at four quarterly checks.
* Barriers 60, 65, 70, 75, 80, 85, 90, 92, 94, 96, 98, 99 and volatilities
  10%, 15%, 20%, 25%, 30%, 35%, 40%, 50%. Compare the deterministic
  derivative with the expected naive derivative. Check both using spot
  and barrier bumps. Independently integrate the terminal-only example.
* Evaluate all five estimators at 4,096 samples per cell, 32 independent
  seeds. Count strictly opposite signs, zero estimates separately, and
  misses where the usual estimate ± 1.96 standard errors lies wholly on
  the wrong side of zero. Report RMSE. Central differences use a separate
  8,192-sample pilot per cell and the existing bump ladder, then frozen bumps.
* For the featured barrier 98 and volatility 25%, also show nested samples
  of 256 through 1,048,576, multiplying by four each time with fixed bumps
  from the grid pilot. The interactive example uses a separate seed.
