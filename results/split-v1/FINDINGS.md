# The split estimator: what was measured

An Asian put is split into a part whose mean is known exactly and a small remainder that is simulated ([derivation](../../docs/SPLIT_ESTIMATOR.md)). This study asks four questions. How much noise does each step remove? Can that be predicted? Is the result biased? Can its error bar be trusted?

    python benchmarks/split_study.py variance --output results/split-v1   (then band, bias, coverage)
    python benchmarks/split_study.py table --output results/split-v1      (prints every table)
    python benchmarks/split_figures.py --split results/split-v1

The 19 contracts are the five Black-Scholes cases of the workbench with more than one fixing and the four Heston cases of [heston-reference-v1](../heston-reference-v1/FINDINGS.md) at every strike. All were fixed before the first run. Errors are measured against the deterministic prices of this repository.

## 1. The gains can be predicted

`predicted_gains` computes the three gains under Black-Scholes from the contract alone, with nothing fitted. [scaling-law-v1](../scaling-law-v1/FINDINGS.md) tests it at the money over a range of volatilities. The five contracts here are a harder test, because they have interest, dividends, uneven dates and strikes away from the money:

| Case | geometric, predicted | geometric, simulated | split, predicted | split, simulated | smooth, predicted | smooth, simulated |
|---|---|---:|---:|---:|---:|---:|
| monthly-K80 | 90.54 | 109 (1.5) | 873 | 830 (32) | 225,100 | 240,000 (2,600) |
| monthly-K100 | 1,479 | 1,514 (5.9) | 91,020 | 90,000 (2,900) | 6,311,000 | 6,220,000 (59,000) |
| monthly-K120 | 2,065 | 2,132 (6.4) | 72,710 | 68,000 (2,300) | 9,698,000 | 9,280,000 (65,000) |
| stress-52 | 132 | 144 (0.44) | 2,657 | 2,640 (45) | 61,670 | 58,500 (580) |
| irregular | 343 | 398 (1.4) | 10,750 | 10,300 (210) | 312,700 | 283,000 (3,300) |

The predictions are within 17% for the control, 7% for the split and 11% for the smoothed split.

## 2. Variance per path

![Variance reduction for every contract](variance.svg)

Times less variance per path than plain Monte Carlo, with jackknife standard errors, from 2^20 paths (2^18 in case D):

| Case | K | geometric | three | split | smooth | kurtosis of smooth |
|---|---|---:|---:|---:|---:|---:|
| monthly-K80 | 80 | 109 (1.5) | 116 (1.5) | 830 (32) | 240,000 (2,600) | 25 |
| monthly-K100 | 100 | 1,514 (5.9) | 2,206 (7.2) | 90,000 (2,900) | 6,220,000 (59,000) | 112 |
| monthly-K120 | 120 | 2,132 (6.4) | 5,880 (25) | 68,000 (2,300) | 9,280,000 (65,000) | 60 |
| stress-52 | 100 | 144 (0.44) | 204 (0.76) | 2,640 (45) | 58,500 (580) | 114 |
| irregular | 105 | 398 (1.4) | 629 (1.9) | 10,300 (210) | 283,000 (3,300) | 170 |
| A | 80 | 101 (1.1) | 135 (1.3) | 1,000 (30) | 20,000 (480) | 585 |
| A | 100 | 804 (4.6) | 2,477 (10) | 95,000 (3,600) | 4,330,000 (83,000) | 346 |
| A | 120 | 1,379 (6.6) | 17,000 (150) | 208,000 (6,400) | 40,500,000 (220,000) | 26 |
| B | 80 | 66.8 (0.91) | 100 (1.1) | 620 (20) | 10,600 (260) | 682 |
| B | 100 | 459 (3.9) | 2,190 (22) | 104,000 (6,600) | 4,800,000 (120,000) | 587 |
| B | 120 | 582 (4.4) | 17,400 (550) | 150,000 (15,000) | 47,800,000 (550,000) | 195 |
| C | 80 | 89 (1.1) | 398 (3.4) | 3,000 (120) | 20,100 (950) | 2,522 |
| C | 100 | 263 (2.8) | 7,400 (120) | 170,000 (13,000) | 11,800,000 (190,000) | 337 |
| C | 120 | 293 (2.8) | 190,000 (23,000) | 1,300,000 (340,000) | 1,350,000,000 (17,000,000) | 157 |
| D | 60 | 9.6 (0.15) | 11.4 (0.15) | 18.3 (0.81) | 90 (3.7) | 512 |
| D | 80 | 24.1 (0.34) | 34 (0.4) | 155 (7.3) | 760 (51) | 1,119 |
| D | 100 | 53.1 (0.64) | 91 (1.1) | 960 (44) | 5,700 (420) | 1,275 |
| D | 120 | 92 (1) | 194 (2.8) | 2,600 (130) | 36,000 (1,800) | 600 |
| D | 140 | 121 (1.2) | 303 (4.4) | 2,610 (72) | 74,000 (1,700) | 109 |

The column "three" uses the geometric put, `G` and `A` as controls. Cost per path is not included; `benchmarks/frontier.py` measures time.

The gains are smallest in case D, which runs for ten years, and at low strikes.

As a check on the estimators and the references together, each of the 95 means was compared with its reference price. The largest difference is 2.34 standard errors, and 10 lie beyond 1.96 where about 5 are expected. The methods share their paths, so these are far from 95 separate tests.

## 3. The split without smoothing gives false confidence in small samples

The remainder is zero unless `G < K < A`. If no simulated path lands in that band, the sample variance is zero and so is the error bar.

![Coverage against the number of paths in the band](coverage.svg)

What counts is the expected number of paths in the band, not the number of paths. Below ten, a nominal 95% interval never held more than 85.2% of the time. In case C at strike 120 only one path in 9,500 reaches the band, and the interval holds 2% of the time with 256 paths and 61% with 16,384. With 54 or more it held 92.7% to 95.4% of the time. With 49, one contract still reached only 88.7%.

**An independent check of Heston C at strike 80 found 75.4% coverage for nominal 95% intervals with smoothing at 256 paths** (1,544 of 2,048 trials). At 4,096 paths, coverage was 91.6% (1,875 of 2,048). A few paths with high variance carry much of the remainder. Its kurtosis is about 2,500.

The [check](../../benchmarks/heston_diagnostics.py) draws fresh monthly variance paths and integrates the conditional remainder by differences of normal CDFs. Each trial uses the first 256 paths of the same 4,096 draws for its smaller budget. Run `python benchmarks/heston_diagnostics.py` with SciPy to reproduce both counts.

The original grid below used 1,000 trials and six-node quadrature. It found 73.2% and 92.8% at those same budgets. At 256 paths, nine of the 19 contracts had coverage below 90%. Neither grid supports a blanket 95% coverage claim.

## 4. Bias from the time step

Black-Scholes paths have no time-stepping error. Under Heston the known part is exact and only the remainder is simulated in steps, so only the remainder can be biased. Three ways of simulating the variance were compared at one step per month.

| Case | K | euler | qe | exact |
|---|---|---:|---:|---:|
| A | 80 | -7.4e-05 (1.0e-05) | -1.3e-05 (1.2e-05) | 1.4e-05 (1.0e-05) |
| A | 100 | -1.8e-05 (3.2e-06) | -2.1e-06 (3.2e-06) | 3.2e-06 (3.0e-06) |
| A | 120 | 7.7e-05 (2.2e-06) | -1.8e-06 (1.8e-06) | 1.8e-06 (1.6e-06) |
| B | 80 | 4.0e-05 (1.5e-05) | -3.4e-05 (1.5e-05) | 1.2e-05 (1.5e-05) |
| B | 100 | 4.5e-05 (2.8e-06) | -2.5e-06 (2.3e-06) | -9.4e-08 (2.8e-06) |
| B | 120 | 1.9e-04 (1.7e-06) | -1.1e-06 (1.3e-06) | -1.9e-06 (1.3e-06) |
| C | 80 | 1.2e-03 (2.3e-05) | 4.4e-05 (3.2e-05) | 3.6e-06 (2.6e-05) |
| C | 100 | 4.9e-04 (4.9e-06) | -3.8e-06 (2.6e-06) | 3.9e-06 (2.1e-06) |
| C | 120 | 2.9e-04 (2.2e-06) | -7.0e-07 (2.4e-07) | 4.8e-07 (2.9e-07) |
| D | 60 | -5.2e-04 (5.3e-04) | -7.0e-04 (4.0e-04) | -7.8e-04 (5.9e-04) |
| D | 80 | -7.2e-04 (4.2e-04) | -2.4e-04 (3.2e-04) | -7.4e-04 (4.1e-04) |
| D | 100 | -6.2e-05 (2.6e-04) | -4.3e-05 (2.4e-04) | -7.9e-05 (2.5e-04) |
| D | 120 | 3.9e-04 (1.6e-04) | -7.6e-06 (1.4e-04) | 2.2e-04 (1.4e-04) |
| D | 140 | 2.6e-04 (1.4e-04) | 2.9e-05 (1.3e-04) | 1.7e-04 (1.4e-04) |

The same prices minus those at four steps per month, on common noise:

| Case | K | euler | qe | exact |
|---|---|---:|---:|---:|
| A | 80 | -5.8e-05 (2.1e-06) | -8.7e-06 (5.1e-07) | 1.6e-06 (9.6e-07) |
| A | 100 | -1.1e-05 (9.7e-07) | -1.7e-06 (2.2e-07) | -1.4e-06 (2.7e-07) |
| A | 120 | 6.3e-05 (4.8e-07) | 2.8e-07 (1.8e-07) | -7.2e-07 (1.4e-07) |
| B | 80 | 5.7e-05 (8.3e-06) | -1.3e-06 (3.1e-06) | 6.2e-07 (1.6e-06) |
| B | 100 | 3.5e-05 (1.5e-06) | 2.4e-06 (5.5e-07) | 2.2e-06 (5.4e-07) |
| B | 120 | 1.6e-04 (8.0e-07) | 2.3e-07 (2.0e-07) | -2.3e-07 (1.5e-07) |
| C | 80 | 1.2e-03 (3.0e-05) | 3.3e-05 (2.8e-05) | -2.1e-07 (2.3e-06) |
| C | 100 | 4.1e-04 (3.4e-06) | -6.1e-06 (1.5e-06) | 3.6e-07 (3.7e-07) |
| C | 120 | 2.7e-04 (2.1e-06) | -7.6e-07 (8.7e-08) | 2.2e-07 (4.0e-08) |
| D | 60 | -3.0e-05 (2.9e-04) | 2.6e-05 (7.6e-05) | 1.3e-04 (4.9e-05) |
| D | 80 | -8.9e-05 (2.4e-04) | -2.6e-05 (6.1e-05) | 1.4e-04 (4.2e-05) |
| D | 100 | 1.3e-04 (1.6e-04) | -3.1e-05 (5.0e-05) | 7.6e-05 (3.1e-05) |
| D | 120 | 2.0e-04 (1.0e-04) | -2.7e-05 (3.4e-05) | 1.6e-06 (2.2e-05) |
| D | 140 | -5.9e-05 (9.5e-05) | -1.6e-05 (3.7e-05) | -2.0e-05 (2.4e-05) |

- **Full-truncation Euler** is clearly biased in cases A to C, by up to 1.2e-3 in case C at strike 80.
- **Quadratic-exponential and exact sampling** stay within 2.9 standard errors of the reference everywhere. Comparing one step per month with four on common noise is a sharper test, and it does find one. In cases A to C it is at most 9e-6 where it can be resolved. In case D the exact scheme moves by up to 1.4e-4 (3.4 standard errors), on a price of 2.12.

The exact scheme samples the variance at the dates exactly but still replaces its integral by the trapezoidal rule, which is where its bias comes from.

## Limits

- Nothing here is a timing.
- Coverage used 1,000 repeats, so each entry has a standard error of about 0.7 points near 95%, and more lower down.
- Case D has fewer paths, and with a standard error of up to 6e-4 it would hide a bias of that size.

## Files

One file per case for `variance-*`, `band-*`, `bias-*` and `coverage-*`. Each records its seed, command, commit, package versions and source hashes. Variance, bias and coverage ran at commit `6c29b52` and the band at `15d4d65`. The estimators did not change between them beyond a shorter Newton iteration and a faster integral for the known part. On the same paths, old and new code agree to 1e-12 on the known parts and to rounding error on the remainders. The coverage files leave out the 1,000 single estimates to save space; the seed reproduces them.

## Coverage in full

| Case | K | split 256 | split 1024 | split 4096 | split 16384 | smooth 256 | smooth 1024 | smooth 4096 | smooth 16384 | paths in the band per 10,000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| monthly-K80 | 80 | 50.5 | 75.3 | 89.8 | 94.2 | 93.8 | 93.5 | 95.5 | 95.6 | 33 |
| monthly-K100 | 100 | 65.4 | 85.0 | 91.9 | 94.8 | 92.4 | 93.7 | 94.9 | 94.2 | 69.6 |
| monthly-K120 | 120 | 61.0 | 83.7 | 90.6 | 94.1 | 94.1 | 94.1 | 93.7 | 93.8 | 53.6 |
| stress-52 | 100 | 81.7 | 90.4 | 93.8 | 94.6 | 91.8 | 94.0 | 93.8 | 94.7 | 213 |
| irregular | 105 | 78.1 | 86.4 | 93.8 | 95.4 | 92.0 | 93.8 | 95.5 | 95.0 | 141 |
| A | 80 | 60.5 | 81.0 | 91.6 | 95.4 | 89.0 | 92.8 | 93.1 | 95.1 | 45.1 |
| A | 100 | 65.0 | 82.7 | 89.8 | 93.1 | 88.6 | 92.9 | 94.7 | 94.7 | 65.2 |
| A | 120 | 54.8 | 80.4 | 90.3 | 94.5 | 92.6 | 94.7 | 94.5 | 95.9 | 42.9 |
| B | 80 | 49.4 | 78.6 | 87.0 | 92.9 | 84.0 | 91.2 | 93.4 | 93.4 | 39.6 |
| B | 100 | 54.0 | 75.7 | 85.9 | 92.7 | 86.4 | 93.0 | 94.8 | 96.9 | 50.8 |
| B | 120 | 19.6 | 50.9 | 76.3 | 88.6 | 90.7 | 93.0 | 93.5 | 94.7 | 9.83 |
| C | 80 | 45.4 | 75.4 | 88.6 | 93.8 | 73.2 | 84.2 | 92.8 | 94.0 | 33.2 |
| C | 100 | 39.6 | 64.9 | 81.0 | 88.7 | 90.1 | 92.8 | 94.1 | 94.3 | 30.1 |
| C | 120 | 2.4 | 8.9 | 30.6 | 61.2 | 90.2 | 94.2 | 93.9 | 93.9 | 1.05 |
| D | 60 | 80.7 | 89.4 |  |  | 86.0 | 90.6 |  |  | 187 |
| D | 80 | 81.4 | 89.0 |  |  | 85.1 | 90.1 |  |  | 213 |
| D | 100 | 77.2 | 87.0 |  |  | 83.8 | 90.2 |  |  | 202 |
| D | 120 | 80.9 | 90.7 |  |  | 89.8 | 92.3 |  |  | 229 |
| D | 140 | 85.2 | 90.6 |  |  | 94.3 | 94.6 |  |  | 280 |
