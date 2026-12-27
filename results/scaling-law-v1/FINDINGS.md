# How the gains scale with the variance of the stock

Three estimators of an Asian put use the geometric average in different ways: the textbook control variate, the split into a known part and a remainder, and the split with the remainder smoothed. [The derivation](../../docs/SPLIT_ESTIMATOR.md) says that their gains over plain Monte Carlo scale in the small-noise limit as the powers -1, -3/2 and -2 of the total variance `σ²T`, and gives the constants under Black-Scholes. This is the test.

Print the tables with `python benchmarks/split_study.py table --output results/scaling-law-v1`. The [reproduction notes](../REPRODUCE.md) describe fresh simulations.

The contract is at the money with twelve monthly fixings, one year and no interest. Every row uses 2^20 paths. A gain is the variance of one plain path divided by the variance of one path of the method, and cost is not included. Standard errors are jackknife errors over 64 groups.

![Gains against total variance for three model families](law.png)

## Black-Scholes

| Volatility | geometric, predicted | geometric, simulated | split, predicted | split, simulated | smooth, predicted | smooth, simulated |
|---|---|---:|---:|---:|---:|---:|
| 0.05 | 23,160 | 23,230 (94) | 7,576,000 | 7,700,000 (400,000) | 2,109,000,000 | 2,090,000,000 (26,000,000) |
| 0.1 | 5,765 | 5,860 (19) | 909,800 | 870,000 (36,000) | 126,600,000 | 126,000,000 (1,300,000) |
| 0.2 | 1,427 | 1,469 (6.3) | 105,100 | 105,000 (3,200) | 7,312,000 | 7,430,000 (76,000) |
| 0.4 | 347 | 366 (1.2) | 11,280 | 10,800 (280) | 393,300 | 387,000 (4,200) |
| 0.6 | 149 | 161 (0.58) | 2,885 | 2,840 (47) | 67,590 | 64,800 (710) |
| 0.8 | 81.01 | 89.3 (0.27) | 1,057 | 1,010 (17) | 18,810 | 17,300 (220) |

The finite-volatility predictions retain the drift, strike density, geometric payoff and conditional spread moments. No constants were fitted. On this six-row Black-Scholes grid the largest relative difference from simulation was 9.26%. The limiting powers alone overstate the smoothed gain by 94% at 80% volatility. The 10% comparison does not extend to the Heston cases or to other strikes.

These predictions were recorded with 20,001 evenly spaced integration points. `mcpricing/scaling.py` now uses 48 Gauss-Legendre points, which moves each prediction by at most 0.03%. Rerunning gives 9.27% for the largest difference. The simulated gains are unchanged.

## Heston

Cases B and C of [heston-reference-v1](../heston-reference-v1/FINDINGS.md), with the whole variance process multiplied by a constant. "Total variance" is the mean of the integral of `v` up to maturity.

| Case | Multiple | total variance | geometric | split | smooth |
|---|---|---:|---:|---:|---:|
| B | 1/256 | 0.00011 | 88,000 (1,200) | 320,000,000 (120,000,000) | 336,000,000,000 (7,900,000,000) |
| B | 1/64 | 0.00045 | 22,100 (310) | 83,000,000 (14,000,000) | 22,000,000,000 (430,000,000) |
| B | 1/16 | 0.0018 | 5,840 (71) | 4,800,000 (3,300,000) | 1,220,000,000 (31,000,000) |
| B | 1/4 | 0.0071 | 1,600 (23) | 870,000 (78,000) | 77,000,000 (1,600,000) |
| B | 1 | 0.029 | 460 (4) | 97,000 (7,200) | 4,900,000 (110,000) |
| B | 4 | 0.11 | 144 (0.9) | 12,800 (550) | 302,000 (8,400) |
| C | 1/256 | 0.00016 | 26,100 (860) | 370,000,000 (120,000,000) | 363,000,000,000 (6,900,000,000) |
| C | 1/64 | 0.00063 | 7,200 (160) | 46,000,000 (57,000,000) | 24,800,000,000 (400,000,000) |
| C | 1/16 | 0.0025 | 2,120 (48) | 9,700,000 (2,000,000) | 1,660,000,000 (27,000,000) |
| C | 1/4 | 0.01 | 670 (11) | 1,100,000 (180,000) | 133,000,000 (2,600,000) |
| C | 1 | 0.04 | 258 (2.2) | 170,000 (11,000) | 11,400,000 (240,000) |
| C | 4 | 0.16 | 122 (0.84) | 38,000 (2,200) | 1,050,000 (33,000) |

## Local slopes

| Family | from | to | geometric | split | smooth |
|---|---|---:|---:|---:|---:|
| gbm | 0.0025 | 0.01 | -0.99 (0.00) | -1.57 (0.05) | -2.03 (0.01) |
| gbm | 0.01 | 0.04 | -1.00 (0.00) | -1.53 (0.04) | -2.04 (0.01) |
| gbm | 0.04 | 0.16 | -1.00 (0.00) | -1.64 (0.03) | -2.13 (0.01) |
| gbm | 0.16 | 0.36 | -1.01 (0.01) | -1.64 (0.04) | -2.20 (0.02) |
| gbm | 0.36 | 0.64 | -1.03 (0.01) | -1.80 (0.04) | -2.29 (0.03) |
| B | 0.00011 | 0.00045 | -1.00 (0.01) | -0.97 (0.29) | -1.97 (0.02) |
| B | 0.00045 | 0.0018 | -0.96 (0.01) | -2.06 (0.51) | -2.08 (0.02) |
| B | 0.0018 | 0.0071 | -0.93 (0.01) | -1.23 (0.50) | -2.00 (0.02) |
| B | 0.0071 | 0.029 | -0.90 (0.01) | -1.58 (0.08) | -1.98 (0.02) |
| B | 0.029 | 0.11 | -0.84 (0.01) | -1.46 (0.06) | -2.01 (0.03) |
| C | 0.00016 | 0.00063 | -0.92 (0.03) | -1.51 (0.92) | -1.94 (0.02) |
| C | 0.00063 | 0.0025 | -0.89 (0.02) | -1.12 (0.90) | -1.95 (0.02) |
| C | 0.0025 | 0.01 | -0.82 (0.02) | -1.55 (0.19) | -1.82 (0.02) |
| C | 0.01 | 0.04 | -0.69 (0.01) | -1.39 (0.13) | -1.77 (0.02) |
| C | 0.04 | 0.16 | -0.54 (0.01) | -1.06 (0.06) | -1.72 (0.03) |

- **Black-Scholes.** The slopes tend to -1, -3/2 and -2 as the variance falls. At high volatility the split and the smoothed split lose their gains faster than that.
- **Case B.** The smoothed split keeps a slope between -1.97 and -2.08 over the whole range. The control's slope goes from -1.00 to -0.84.
- **Case C.** The slopes approach the powers slowly. At the size of the original case the control's gain falls with a power between -0.54 and -0.69. It fades more slowly than the law says, though from a lower level than in case B.
- **The split without smoothing** is too noisy at small variances to give a useful local slope. At a multiple of 1/64 in case C its standard error is larger than the gain itself. Very few paths reach the band there, and a handful of them carry the variance.

## Earlier runs

The Black-Scholes rows were run three times with different random numbers. The first run had the control only and averaged ratios over groups, which is biased when the tails are heavy. The second pooled the variances, as here, and gave slopes of -1.004, -1.601 and -2.107 over the whole range. This one gives -1.002, -1.605 and -2.106.
