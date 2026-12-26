# One law for Asian options and baskets

**The gains of the geometric control, the split and the smoothed split grow as the powers 2, 3 and 4 of one ratio, R = sd(log G) / E[V], whether the average runs over dates, assets or both.** `G` is the geometric average, `V` the variance of the log-prices around `log G` on one path. [Derivation](../../docs/notes/baskets.md).

![Gains against R for nine families](law.svg)

Top: strike 100, with predicted lines for 2, 5 and 30 equal assets. Bottom: all strikes, divided by a closed form in moneyness, sd(log G) and the coefficient of variation of `V`. A gain is the variance of a plain path over that of the method, cost not included.

| Fitted slopes, R above 1 | R | control | split | smoothed |
|---|---|---:|---:|---:|
| Correlation 0 to .99, 5 assets | 2.8 to 622 | 1.96 | 2.95 | 3.98 |
| Same, 30 assets | 4.2 to 515 | 1.97 | 2.95 | 3.99 |
| E[V] alone | 10 to 320 | 1.99 | 3.04 | 4.02 |
| Var(log G) alone, up to .04 | 20 to 80 | 1.93 | 2.81 | 3.84 |
| Var(log G) alone, from .16 | 160 to 640 | 1.57 | 2.30 | 3.07 |
| Volatility, Asian option | 9 to 37 | 1.97 | 3.11 | 4.11 |

## 30 assets: CPU seconds to a standard error

Volatility 20%, strike 100, set-up and pilot included, at least 1,024 paths; extrapolated beyond 131,072.

| Correlation | Error | plain | control | split | smoothed |
|---:|---:|---:|---:|---:|---:|
| .3 | 0.001 | 24 | 0.19 | 0.023 | 0.0041 |
| .3 | 0.00001 | 240,000 | 1,700 | 220 | 12 |
| .9 | 0.001 | 65 | 0.020 | 0.0012 | 0.0038 |
| .9 | 0.00001 | 650,000 | 39 | 0.42 | 0.0038 |

A smoothed path costs about five plain ones.

## Negative loadings

If one asset falls when the average rises, the remainder lives on two intervals. With weights .7 and .3, correlation -.9, volatility 40% and strike 100, the price is 7.5300. The interval next to the strike alone gives an error of -0.031; both give 0.0007, with standard error 0.0007.

## Where it fails

- **Large Var(log G):** the variance of the put stops growing, so the powers fall (fifth row).
- **R near 1 or below:** 30 independent assets reach 0.5. At strike 90 the split is then worse than plain Monte Carlo (gain 0.24).
- **Different spots** (80 to 120): the control's gain stops near 809 at correlation .99. Weighting the geometric average by the forwards gives 1.3 million.
- **Different volatilities:** the control's gain levels off at 3,740 while the smoothed gain has slope 9 in R.
- **Equal correlations need no simulation:** the reference convolution takes milliseconds.

## Checks

Deterministic prices exist for 192 of 264 puts. The smoothed split is beyond 1.96 standard errors in 9, at most 2.94. That largest group is three strikes on shared paths; two new seeds, not stored, gave both signs. For the 36 puts with uneven assets or spots, QuantLib's Choi engine agrees within three standard errors or 1e-6 each. At a coarser setting it had been off by 0.0015.

**Not done:** no deterministic check of the 18 Asian baskets, only agreement between estimators; no timing for uneven baskets.

## How it was run

2^20 paths per case, 64 jackknife groups, grid fixed first, one thread, 26 December 2026. Other programs loaded the CPU by 41% before the timing run.

```sh
python benchmarks/basket_study.py gains --output results/baskets-v1
python benchmarks/basket_study.py time --output results/baskets-v1
python benchmarks/basket_report.py quantlib --output results/baskets-v1
python benchmarks/basket_study.py report --output results/baskets-v1
```
