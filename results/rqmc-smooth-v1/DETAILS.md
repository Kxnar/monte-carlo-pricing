# Details: scrambled Sobol' points on the split and smoothed Asian put

**Question.** The arithmetic Asian put is split into an exactly known part and a small remainder, and the geometric average is integrated out of the remainder (`mcpricing/conditioning.py`). Do scrambled Sobol' points (RQMC) still gain on top of that?

**Answer.** Under GBM, yes: 35 to 93 times lower RMSE than independent paths at n = 4096, and more at larger n in four of the five cases. Under Heston the gain is 3 to 14 times in cases A and B and about 2 times in case C, where intervals also undercover. The reason is the shape of the integrand, not the kinks of the `qe` scheme.

RMSE of one observation at n = 4096, **independent paths / scrambled points** (`summary.md` has every n; 32 observations per cell, so single values carry 10 to 20% noise, more with heavy tails):

| case | plain put | geometric control | split | split + smoothing | same, wide tails | gain, last column | RQMC slope, last column |
|---|---|---|---|---|---|---|---|
| monthly-K80 | 1.3e-2 / 4.8e-4 | 9.9e-4 / 2.3e-4 | 3.8e-4 / 3.4e-4 | 2.2e-5 / 9.4e-7 | 1.7e-5 / 2.3e-7 | 76 [57, 107] | -1.06 [-1.13, -1.00] |
| monthly-K100 | 1.0e-1 / 4.5e-4 | 2.3e-3 / 2.7e-4 | 2.2e-4 / 2.7e-4 | 3.7e-5 / 4.5e-6 | 1.8e-5 / 4.7e-7 | 37 [26, 53] | -0.89 [-0.96, -0.81] |
| monthly-K120 | 1.6e-1 / 6.6e-4 | 4.1e-3 / 3.3e-4 | 5.5e-4 / 5.9e-4 | 7.4e-5 / 3.1e-6 | 4.5e-5 / 4.8e-7 | 93 [58, 142] | -1.03 [-1.09, -0.95] |
| irregular | 1.1e-1 / 1.2e-3 | 6.6e-3 / 1.1e-3 | 1.3e-3 / 1.3e-3 | 2.1e-4 / 3.1e-5 | 1.2e-4 / 2.1e-6 | 58 [41, 82] | -0.99 [-1.07, -0.92] |
| stress-52 | 2.9e-1 / 1.8e-3 | 2.1e-2 / 1.9e-3 | 5.8e-3 / 3.9e-3 | 1.3e-3 / 1.2e-4 | 4.9e-4 / 1.4e-5 | 35 [24, 48] | -0.98 [-1.06, -0.91] |
| Heston A, K=80 | 2.6e-2 / 2.6e-3 | 2.7e-3 / 8.9e-4 | 6.4e-4 / 6.1e-4 | 1.7e-4 / 3.0e-5 | 1.7e-4 / 3.3e-5 | 5.0 [3.5, 6.9] | -0.84 [-0.93, -0.71] |
| Heston A, K=100 | 1.2e-1 / 3.9e-3 | 3.1e-3 / 7.9e-4 | 3.8e-4 / 3.4e-4 | 4.9e-5 / 1.2e-5 | 4.3e-5 / 7.4e-6 | 5.8 [4.5, 7.6] | -0.70 [-0.77, -0.64] |
| Heston A, K=120 | 2.2e-1 / 1.8e-3 | 4.4e-3 / 8.2e-4 | 3.5e-4 / 3.3e-4 | 3.1e-5 / 3.1e-6 | 3.1e-5 / 2.2e-6 | 14 [10, 20] | -0.79 [-0.85, -0.73] |
| Heston B, K=80 | 2.5e-2 / 3.2e-3 | 3.0e-3 / 1.5e-3 | 1.0e-3 / 8.7e-4 | 2.4e-4 / 8.2e-5 | 2.2e-4 / 7.8e-5 | 2.8 [2.0, 4.3] | -0.68 [-0.75, -0.62] |
| Heston B, K=100 | 8.9e-2 / 9.6e-3 | 4.3e-3 / 9.3e-4 | 2.7e-4 / 3.1e-4 | 4.1e-5 / 1.6e-5 | 3.3e-5 / 1.0e-5 | 3.2 [2.2, 5.2] | -0.74 [-0.81, -0.67] |
| Heston B, K=120 | 1.4e-1 / 8.7e-3 | 5.9e-3 / 1.1e-3 | 2.7e-4 / 3.1e-4 | 1.8e-5 / 3.6e-6 | 1.6e-5 / 3.5e-6 | 4.5 [3.0, 6.4] | -0.74 [-0.81, -0.66] |
| Heston C, K=80 | 6.6e-2 / 1.2e-2 | 7.1e-3 / 3.0e-3 | 1.1e-3 / 1.4e-3 | 4.8e-4 / 4.2e-4 | 5.2e-4 / 3.0e-4 | 1.7 [1.2, 2.6] | -0.47 [-0.55, -0.39] |
| Heston C, K=100 | 1.5e-1 / 2.9e-2 | 8.9e-3 / 3.0e-3 | 3.6e-4 / 6.1e-4 | 3.6e-5 / 2.5e-5 | 4.0e-5 / 2.3e-5 | 1.7 [1.2, 2.4] | -0.60 [-0.67, -0.52] |
| Heston C, K=120 | 1.7e-1 / 3.7e-2 | 9.5e-3 / 2.9e-3 | 1.4e-4 / 1.0e-4 | 4.1e-6 / 1.5e-6 | 4.6e-6 / 2.0e-6 | 2.3 [1.7, 3.0] | -0.72 [-0.79, -0.64] |

![RMSE against n](rmse-vs-n.svg)

**Set-up.** One observation is the mean over n paths: one scrambled point set, or n independent paths. The smoothed remainder needs m - 1 normals under GBM (the direction that moves log G is removed by one Householder reflection, `mcpricing/smooth_qmc.py`) and 2m - 1 under Heston. Slopes are of the standard deviation, n = 256 to 16,384, with 95% bootstrap intervals. GBM estimates are unbiased; Heston uses `qe` with one step per month. The ordering and the tail width were chosen on separate pilot seeds and then frozen: PCA; for Heston variance and return coordinates interleaved; the first two coordinates drawn from N(0, 1.3^2) with the likelihood ratio as weight ("wide tails"). For Heston a width of 1.15 was 4% better in the pilot, within its noise; one setting was kept for both.

**Slopes: theory and measurement.** A smooth, bounded integrand would allow about -1.5. The edge of the smoothed remainder is indeed smooth in the path, but the integrand is unbounded at infinity. The outermost cell of width 1/n then keeps an error of order 1/n, up to logarithms, so the prediction is -1. Four of the five GBM slopes agree; monthly-K100 is slightly flatter. Widening does not change the exponent, because the other coordinates stay unbounded, but it cuts the RQMC error 4 to 15 times at n = 4096 under GBM. The split without smoothing jumps at G = K and few paths land near the jump: RQMC gains 0.6 to 1.5 times there. Smoothing is what makes RQMC useful. This argument is a heuristic: the scrambling is a hash, not Owen's (see `results/rqmc-v1`).

**Why Heston gains less** (`diagnosis-*.json`). The mean dimension is the average size of the interactions, weighted by variance; it is 1 for a sum of one-coordinate functions. It is 1.0 to 1.1 under GBM, where one coordinate enters 84 to 96% of the variance. It is 1.4 to 2.4 in A and B and 2.2 to 4.2 in C, mostly through the variance coordinates. Rare paths add to this: in case C at K = 80 the most extreme 0.1% of paths carry 81% of the variance. Points that are even in low dimensions help little with either. Replacing `qe` by the exact variance law, tabulated as a smooth function of the normal, changed the standard deviation by a factor of 1.03 on average (0.85 to 1.30 by strike, unpaired noise), so the branch switch, the square root and the mass at zero are not what limits RQMC. For case C that table is coarse (error up to 3e-4 in sqrt(v)).

**Time-stepping bias with one step per month** (n = 8192, 32 randomisations; difference from four steps on the same points, whose own bias was within two standard errors of zero for `qe`):

| `qe` | K = 80 | K = 100 | K = 120 |
|---|---|---|---|
| A | -8.6e-6 ± 0.8e-6 | -2.0e-6 ± 0.3e-6 | 0.2e-6 ± 0.2e-6 |
| B | -6.4e-6 ± 4.0e-6 | 4.7e-6 ± 0.7e-6 | 0.3e-6 ± 0.3e-6 |
| C | 2.1e-4 ± 0.7e-4 | -2.4e-6 ± 2.2e-6 | -0.46e-6 ± 0.10e-6 |

The bias is now resolved in five of nine cells (C at K = 80 only at three standard errors, with heavy tails). It is small, but at n = 16,384 it already equals the RQMC error in case A at K = 80. Use two steps when averaging many randomisations. The earlier -3.6e-5 ± 1.4e-5 for A at K = 80 was mostly noise: the direct value here is -8.0e-6 ± 3.4e-6. Euler is much worse, up to 1.2e-3 (C, K = 80). Even the exact variance law has a small bias (up to 3e-6), because the time integral of the variance is still a trapezoid.

**Intervals** (nominal 95%, Student t over 8, 16 or 32 randomisations, 4,000 / 2,000 / 1,000 intervals).

- GBM monthly-K100 with wide tails: 94.3 to 95.3% in all cells. Without them the skewness is 2 and 8 randomisations cover only 92.2% (n = 64) and 90.3% (n = 256).
- **Case C at K = 80 fails**, as suspected: with wide tails 81.7, 85.0 and 87.9% at n = 64, and 90.0, 92.3 and 93.9% at n = 256. At n = 64 without widening, 660 of the 666 misses with 8 randomisations lay below the true price: the rare large paths are missing.
- A at K = 80 covers 91.6 to 93.1% and B at K = 80 90.9 to 95.5% with wide tails. Without them A at K = 80 stays at 88.9 to 91.1%.
- At K = 80 in C, coverage of the estimator's own mean is no better, so the tails and not the bias cause the failure. In A, and in C at K = 100, the bias costs up to 3.6 points at n = 256.

**Cost** (`timings.json`, K = 100). Scrambled points make the smoothed estimate 1.3 to 1.4 times as slow as independent paths. Efficiency, 1 / (MSE x seconds), of RQMC over independent paths, both smoothed with wide tails, at n = 8192: about 1,900 (monthly-K100), 1,100 (stress-52), 11 (A), 9 (B) and 2 (C). These use single 32-observation errors, so read them as orders of magnitude. The known part is not included: 0.1 ms for GBM, 35, 75 and 236 ms for A, B and C, against 0.9 to 1.0 s for 32 randomisations. Medians of 9 interleaved runs on one thread; other programs used about 23% of the processor.

## Caveats and records

- With the split alone, many observations contain no path near the strike and are exactly equal. Its slopes are then unreliable, and have no interval, or no value, for strike 120 in B and C.
- **The `root_seed` inside `provenance` is wrong** (20261225, copied from the first study). The seed used was 20261230; recorded errors were regenerated from it with zero difference for B and monthly-K100 at n = 256. The scripts now also record the right one. This is their only change since the runs, so the recorded hashes of the study and diagnosis scripts match commit 228b3e2.
- Within a cell the RQMC methods use different randomisations, while the Monte Carlo methods share their normals.
- A first timing run was stopped and discarded because one of our own jobs was still running.
