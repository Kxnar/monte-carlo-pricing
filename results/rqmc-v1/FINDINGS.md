# Randomised quasi-Monte Carlo for the arithmetic Asian put

**Question.** How much does scrambled Sobol' sampling (RQMC) add to the geometric control under GBM, and when?

**Set-up.** The six contracts of `workbench.asian_cases()`; errors are against the deterministic price of `mcpricing/convolution.py`. One observation is the mean over n paths: one scrambled point set for RQMC, n independent paths for Monte Carlo. All methods use the same n. The control is the geometric put with the coefficient of a separate plain Monte Carlo pilot (65,536 paths), unless stated. RMSE ratios below come from 32,000 observations per cell; slopes come from 32 observations at each n from 2^10 to 2^16. Every table is in `summary.md`, generated from the JSON files here.

**RQMC alone gains a lot, and the path construction decides how much.** RMSE at n = 1024, Monte Carlo divided by RQMC (`summary.md`, "RMSE ratios"):

| case | increments | bridge | PCA | PCA, control on both sides |
|---|---|---|---|---|
| monthly-K80 | 2.3 | 4.7 | 10.5 | 2.8 |
| monthly-K100 | 6.3 | 19.6 | 78.8 | 5.9 |
| monthly-K120 | 13.5 | 39.5 | 151.5 | 7.2 |
| irregular | 9.7 | 21.6 | 62.5 | 5.4 |
| stress-52 | 4.1 | 18.0 | 89.6 | 7.4 |

The order follows how much of the variance of the average the first coordinate explains. For stress-52 that is 5.1% (increments), 74.5% (bridge) and 98.4% (PCA), computed exactly.

**On top of the control the gain is much smaller.** The control has already removed most of the part that RQMC integrates well. With it, the slopes for monthly-K100 are -0.46 [-0.53, -0.39] (increments), -0.57 [-0.64, -0.50] (bridge) and -0.64 [-0.72, -0.57] (PCA). PCA without the control has -0.95 [-1.03, -0.85].

**So the control stops mattering for PCA as n grows.** At n = 1024 it still divides the PCA error by 2.9 for monthly-K100, but by 0.99 for stress-52, where it does nothing. At n = 65,536 the factor lies between 0.89 and 1.32 in the five cases with more than one fixing (32 observations, so roughly 10 to 20% noise). For plain Monte Carlo it stays between 10 and 48.

**Cost.** Making and scrambling the points, the inverse normal and the matrix product make an RQMC path dearer. With PCA and the control at n = 1024, an estimate takes 3.2 to 6.1 times as long as Monte Carlo with the control in the five cases with more than one fixing (`timings.json`). Efficiency, 1 / (RMSE^2 x seconds), relative to Monte Carlo with the control at n = 1024 (`summary.md`, "Efficiency"):

| | monthly-K80 | monthly-K100 | monthly-K120 | irregular | stress-52 |
|---|---|---|---|---|---|
| PCA + control | 2.1 | 10.8 | 10.3 | 4.7 | 16.0 |
| bridge + control | 0.67 | 2.8 | 2.6 | 2.5 | 2.5 |
| increments + control | 0.51 | 1.4 | 0.75 | 1.2 | 0.91 |

So increments lose to Monte Carlo with the control in three of five cases once time is counted, and the bridge loses at strike 80. At n = 64 every RQMC method loses for monthly-K100, PCA with the control included (0.54), because each scramble has a fixed cost. Pilot fits are not counted: for monthly-K100, 0.03 s for the Monte Carlo pilot and 0.07 to 0.10 s for an RQMC one, against 0.04 s for the estimate itself, so at small n the pilot dominates. Timings are medians of 5 interleaved runs of single estimates. Our own background jobs were suspended, but other programs kept the processor about 38% busy; quartiles are often 10 to 20% apart, sometimes more, so small differences mean nothing.

**The choice of coefficient matters little for RQMC.** Relative to the plain Monte Carlo pilot coefficient, one fitted across 64 pilot randomisations (also 65,536 paths) gave between 9% lower and 25% higher RMSE, and beta = 1 between 9% lower and 39% higher. The best coefficient chosen afterwards would have saved at most 11%. Hickernell, Lemieux and Owen (2005) are right that the best value differs (0.45 against 0.93 for stress-52 with PCA at n = 1024), but the error is flat around it and a fit to 64 means is noisy. No choice wins everywhere; the plain pilot is adequate.

## Where it does not work

- **Intervals with one fixing.** At n = 1024 without the control, the nominal 95% Student-t interval covers 91.5% [90.6, 92.3], 92.2% and 92.3% of the time with 8 randomisations (the three constructions are the same method here), and 92.6%, 92.8% and 93.7% with 32. More points do not help: the skewness of a randomisation mean grows from 1.0 at n = 64 to 1.3 at n = 1024. The normal quantile is unbounded, so the payoff still varies by several units inside the cell u < 1/n. That single cell carries 77% of the variance at n = 64 and 87% at n = 65,536 (`scramble-cells.json`, an exact calculation). It also limits the slope to about -1. With more fixings, coverage of the RQMC intervals was between 93.3% and 96.5%.
- **Strike 80 at small n.** At n = 64 with the control on both sides, RQMC gains only 1.07 to 1.15 times. Few paths are in the money. Plain Monte Carlo intervals are poor here too: 91.6% [90.7, 92.4] with 8 observations.
- **Increments with 52 fixings.** Slope -0.56 [-0.62, -0.49], about the rate of Monte Carlo; the error is 4 times lower at n = 1024, but no longer pulls away.
- **The scrambling is not Owen's.** It is a hash with one 32-bit seed per dimension. Estimates are unbiased and the net structure is kept, but for f(u) = u the variance is between 0.26 and 2.26 times that of true nested scrambling, depending on n (`scramble-linear.json`). On the Asian put the RMSE ratio was 0.87 to 1.03 in every cell tested (`scramble-*.json`). Owen's variance theorems therefore do not cover these results; the measured slopes stand on their own.

## Records

Accuracy and coverage files were produced by the longer `mcpricing/qmc.py` of commit 31a5126; commit 48394b9 shortened it, and prices, standard errors and coefficients were bit-identical in every comparison made. The first coverage process was stopped from outside after one case and the rest rerun with the same seeds. `failure-scramble-check-*.json` is a crash of the check on its last, meaningless cell (zero error with one fixing and the control); its parts were then rerun separately.
