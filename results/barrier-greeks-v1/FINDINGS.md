# Barrier Greeks: findings

**The pathwise delta of a barrier put is wrong, often in sign, and no number of paths repairs it.** For a one-year down-and-out put ($S_0=100$, $K=110$, $B=90$, monthly monitoring) delta is $+0.0603$. The naive pathwise estimator, which differentiates the payoff and ignores the knock-out, converges to $-0.1454$. Vega is $-9.421$ and it converges to $+2.180$. These four numbers are integrals, not simulations; refining the grid moves them by less than $10^{-12}$, and nothing in the study by more than $1.2\times10^{-11}$ ([references.csv](references.csv)). Over the 32 contracts of the study the limit has the wrong sign for 22 deltas and all 32 vegas.

Sampling only surviving paths and doing the last step in closed form (`oss_conditional`) is unbiased. Per path, its delta variance is 9.0 to 77 times smaller than that of the likelihood ratio and its vega variance 9.5 to 261 times smaller (medians 13 and 52). It costs 5.5 to 11 times as much CPU time per path (on the contract above 14.9 ms against 1.37 ms for 4,096 paths). Per CPU second that leaves a median gain of 1.5 for delta and 6.2 for vega; on the contract above it is 1.27 ± 0.16 and 4.65 ± 0.59 ([gains.csv](../barrier-greeks-v2/gains.csv)).

## Setting

$r=3\%$, $q=1\%$, $\sigma=25\%$, $T=1$; $B\in\{70,80,90,95\}$, $K\in\{100,110\}$, $m\in\{4,12,52,252\}$ equally spaced dates; 4,096 paths, 40 independent repeats. Budgets of $2^{14}$ and $2^{16}$ paths were run on two contracts only, to keep the study near ten minutes. ± is one standard error. Derivations are in [docs/BARRIER_GREEKS.md](../../docs/BARRIER_GREEKS.md).

## What each method does

Path variance of the likelihood ratio divided by that of `oss_conditional`, RMSE of delta (both from [trials.csv](trials.csv)), and the variance ratio divided by the ratio of CPU seconds ([gains.csv](../barrier-greeks-v2/gains.csv)):

| Contract | Variance ratio, delta | Variance ratio, vega | RMSE likelihood ratio | RMSE `oss_conditional` | RMSE finite differences | Gain per CPU second, delta / vega |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B70 K110, 4 dates | 9.80 ± 0.07 | 12.3 ± 0.1 | 0.0175 ± 0.0016 | 0.0056 ± 0.0006 | 0.0178 ± 0.0023 | 0.89 ± 0.11 / 1.12 ± 0.13 |
| B70 K110, 252 dates | 46.2 ± 0.6 | 42.9 ± 0.6 | 0.143 ± 0.016 | 0.0183 ± 0.0019 | 0.0179 ± 0.0018 | 8.5 ± 1.0 / 7.8 ± 0.9 |
| B90 K110, 12 dates | 13.8 ± 0.2 | 50.4 ± 0.8 | 0.0063 ± 0.0007 | 0.0020 ± 0.0003 | 0.0055 ± 0.0006 | 1.27 ± 0.16 / 4.7 ± 0.6 |
| B95 K110, 4 dates | 28.6 ± 0.6 | 107 ± 2 | 0.0031 ± 0.0003 | 0.00051 ± 0.00005 | 0.0073 ± 0.0007 | 2.8 ± 0.4 / 10.7 ± 1.3 |
| B95 K110, 252 dates | 12.6 ± 0.5 | 190 ± 9 | 0.0107 ± 0.0010 | 0.0037 ± 0.0004 | 0.0035 ± 0.0003 | 1.53 ± 0.16 / 23.2 ± 2.5 |

- **Naive pathwise.** None of its 2,560 intervals for delta and vega covers the true value. The simulated error agrees with the exact boundary term on every contract: the largest of 64 z-scores is 2.51 ([summary.csv](summary.csv), `bias_formula_z`).
- **Likelihood ratio.** Unbiased (largest |z| 2.33 in 64), simple and cheap per path, but its variance grows with the number of dates. From 4 to 252 dates at B70 K110 the RMSE of delta rises from 0.0175 ± 0.0016 to 0.143 ± 0.016.
- **One-step survival.** With and without the closed-form last step: unbiased (largest |z| 2.67 in 128), mean coverage of the 95% intervals 94.3% to 94.9%. The closed form matters when the last step is long: it divides the delta variance by 21 at B95 K100 with 4 dates and by only 1.01 to 1.13 at K110 with 252.
- **Central finite differences.** Biased, and the best bump must be found. At B80 K110 with 12 dates and $2^{14}$ paths the RMSE of delta is 0.067 for a bump of 0.05, 0.0071 for 5 and 0.026 for 16 ([fd_u_curve.csv](fd_u_curve.csv), [plot](fd-error-vs-bump.svg)).

## Where one-step survival loses

- **Against the likelihood ratio, for delta with few dates.** Per path it never loses. Per CPU second, plain one-step survival is worse by more than two standard errors on 15 of 32 deltas, better on 7 and undecided on 10. The closed-form last step repairs this only to a draw: better on 21 deltas, undecided on 11, among them all eight B70 and B80 contracts with 4 or 12 dates. For vega it is better on 30 and undecided on 2 (B70 with 4 dates).
- **Against finite differences at 252 dates.** At 4,096 paths finite differences have the lower RMSE for delta on 5 contracts and for vega on 5, nine of these ten at 252 dates. The clearest is delta at B90 K110: 0.0044 ± 0.0004 against 0.0075 ± 0.0007. They also need 2.3 to 5.8 times less CPU time per path, so at this budget their mean squared error times CPU seconds is lower on 15 deltas and 11 vegas, nearly all with 52 or 252 dates ([timings.csv](../barrier-greeks-v2/timings.csv), [summary.csv](summary.csv)). The advantage does not last, because the bias does not shrink with more paths at a fixed bump and only slowly at the best one: for vega at B90 K110 with 12 dates and 65,536 paths their RMSE is 0.450, nearly all of it bias (−0.410 ± 0.030), against 0.038 for `oss_conditional`, and their 95% interval covers 42.5% of the time ([budget_scaling.csv](budget_scaling.csv)).

## What went wrong

- **The bump pilot is not safe.** On five of the eight B80 contracts it chose the largest bump allowed, 16. Delta is then biased by 0.0075 to 0.0253 and the interval covers in 0% to 5% of the repeats ([fd_pilots.csv](fd_pilots.csv), [summary.csv](summary.csv)). Finite differences have |z| above 3 on 14 of 32 deltas and 15 of 32 vegas.
- **The code behind this folder drew truncated normals with an inverse accurate to $1.15\times10^{-9}$ only** (commit `6996d6e`; [metadata.json](metadata.json) says `ca54216`, whose `mcpricing/barrier.py` is the same). The current code uses one accurate to about $10^{-15}$. Repeating 512 of the 2,560 trials of the two survival estimators on their seeds moves no estimate by more than $2.5\times10^{-8}$ of its standard error ([replay-K100.csv](../barrier-greeks-v2/replay-K100.csv), [replay-K110.csv](../barrier-greeks-v2/replay-K110.csv)), so the accuracy numbers here stand. The files of this folder other than this page are unchanged.
- **Timings.** [timings.csv](timings.csv) here belongs to the older code. The seconds quoted above come from the current code ([timings.csv](../barrier-greeks-v2/timings.csv), commit `d4fbdb5`): CPU seconds on one thread, 7 rounds in random order. The machine was not idle: other programs used 26% of it just before the run and the average load during it was 59%. A cost ratio therefore carries a standard error of about 11%, which is included in the ± of every gain; paired wall-clock ratios agree with it ([gains.csv](../barrier-greeks-v2/gains.csv)). The accurate inverse is also the faster one: the survival estimators take 0.65 ± 0.09 to 0.87 ± 0.09 of the CPU time they took with the old one, on four contracts.
