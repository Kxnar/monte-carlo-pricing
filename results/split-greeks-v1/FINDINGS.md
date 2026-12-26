# Delta, gamma and vega: the control fades, the smoothed split does not

A trader needs the sensitivities as well as the price. The three methods of [SPLIT_ESTIMATOR.md](../../docs/SPLIT_ESTIMATOR.md) can all be differentiated, but not equally well.

**For delta and gamma the gain of the textbook control falls from order R² to R. The smoothed split keeps R⁴.** `R` is the common noise of the two averages divided by the gap between them.

![Gains for price, delta, gamma and vega against R](gains.svg)

A gain is the variance of a plain path divided by that of the method. Each point is one contract. The dashed lines have slopes 2, 3 and 4 for the price and 1, 3 and 4 for the Greeks; only their height is fitted. All plain estimators use pathwise derivatives, for gamma with a likelihood-ratio weight on top.

| Contract | Greek | Textbook control | Split | Split, smoothed |
|---|---|---:|---:|---:|
| Black-Scholes, one year, at the money | delta | 31 | 10,600 | 3,530,000 |
| | gamma | 54 | 7,280 | 114,000,000 |
| | vega | 279 | 1,500 | 723,000 |
| Heston B, one year, at the money | delta | 42 | 4,540 | 859,000 |
| | gamma | 70 | 2,950 | 4,920,000 |
| | vega | 114 | 1,230 | 486,000 |
| Heston B, strike 80 | delta | 7.6 | 39 | 10,600 |
| Heston C (violent variance), strike 80 | delta | 12 | 21 | 1,220 |
| Heston D, ten years, at the money | delta | 7.4 | 4.6 | 2,040 |

[tables.md](tables.md) has every number with its standard error.

**Slopes.** Straight lines through the variance families give 0.87 to 1.28 for the control's delta and gamma, 2.8 to 3.4 for the split and 3.8 to 4.6 for the smoothed split. The control's vega has slope 1.2 to 1.4 away from the money and 1.5 to 2.2 at the money, where the jump it cannot match nearly vanishes.

## Where it fails

- **The split without smoothing.** Its Greeks need likelihood-ratio weights, which divide by the volatility of each month. In case C the variance can reach zero, the weight for vega is then unbounded, and there is no gain at all ("none" in the tables). Over ten years its delta, gamma and vega are worse than plain simulation in 8 of 15 cells.
- **Small samples in hard cases.** Smoothed 95% intervals from 1,024 paths hold 83% of the time for price and vega in case C at strike 80. With 4,096 paths they hold 90 to 95%. The coverage run for the ten-year case D was stopped before it finished, so nothing is recorded for it.
- **Correlation close to ±1.** The six quadrature nodes are then too few. In a two-date test the relative error of gamma is about 1e-9 at -0.999 and 3% at -0.9999 ([check](../verify-greeks-v1/FINDINGS.md)).

## Is it unbiased?

The estimates were compared with deterministic prices and Greeks on all 19 contracts.

- **Black-Scholes, five contracts.** One of them gave z-scores up to 3.6 for all four numbers, which share their paths. So I added 400 fresh samples per contract. Their z-scores have means between -0.16 and +0.16 (standard error 0.05). The largest belong to delta, with opposite signs in two contracts. A separate test replaces the random numbers by quadrature nodes and reproduces the references to 1e-12, so I take these for chance.
- **Heston, 14 contracts.** With one variance step a month, price, delta and vega stay within 2.6 standard errors. Gamma at strike 120 does not, in the three one-year cases (z = 3.4, -3.2 and 5.2). That is the time-stepping bias, and it is small: 0.0007%, 0.0013% and 0.017% of gamma. With four steps those three are within 1.4.
- **Case B, strike 80.** At four steps the price and delta had z = -2.8 and -3.2. Eight new samples of the same size give +0.6 and -0.5 when pooled, and -2.0 for gamma.

**A mistake worth recording.** Case C first showed z = 14 for vega. The estimator was right. I had called the reference recursion with its default settings, which are off by 2e-5 there. With the settings recorded for that case in [heston-reference-v1](../heston-reference-v1/FINDINGS.md), z is 1.4 and -0.7. Before that, finite differences of the reference had caused z-scores of up to 38 for delta and gamma; its derivatives are now exact. The flawed records are not included.

## How it was run

The contracts and families are those of [split-v1](../split-v1/FINDINGS.md). The stages `repeat` and `again` were added after `accuracy` had been seen. 2^20 paths per contract, 2^18 in case D. No timings were taken.

```sh
python benchmarks/greeks_study.py law --output results/split-greeks-v1      (then variance, accuracy, repeat, again, coverage)
python benchmarks/greeks_study.py report --output results/split-greeks-v1
```

Windows 11, Intel Core i9-10900K, Python 3.14.6, NumPy 2.5.4, SciPy 1.18.1.
