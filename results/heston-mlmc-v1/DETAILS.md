# Heston multilevel study: details

The result is in [FINDINGS.md](FINDINGS.md). Brackets hold standard errors.

## Coupling: share the variance, not the Brownian motion

![Variance of the level corrections](variance.svg)

Multilevel needs corrections whose variance falls quickly with the step, like h^beta. When the coarse grid reuses exact variances of the fine grid, beta is 1.92 to 1.99 in all four cases at strike 100 without a control. When the grids share Brownian increments instead, QE has 1.99 (0.004) in A, 1.17 (0.07) in B and 0.32 (0.02) in C (`rates.csv`). In case C, multilevel on Euler paths with controls needs 1.3 to 7.8 times the variance steps of one level at targets of 0.01 or less (`summary.csv`).

Two suspected causes of the slow QE rate were tested and rejected: the part of its formula that is not monotone in the normal, and the switch between its two branches (`qe-coupling.json`). The cause is open.

The largest of 630 telescoping checks is 3.11 standard errors, about what chance gives.

## Achieved errors

Every method picks its step size and sample sizes by one rule from a pilot, then runs 50 or 200 times on fresh paths. Of 1,512 configurations, 1,116 were run. The other 396 exceeded the step limit and are listed as not run. The rule spends the whole error budget, so many runs should land just above the target by chance. 74 of the 1,116 lie above it by more than the 95% limit for sampling noise, where 56 are expected.

- **Euler in case B at strike 80 fails for a real reason.** With three controls, the pilot put the bias at two steps per month at -0.00004 (0.00034), and the runs show -0.00095 (0.00010). The error is 1.38 times the target of 0.001.
- **Tiny samples fail.** With controls the rule sometimes asks for fewer than 30 paths. Errors then reach 1.88 times the target, and intervals hold as little as 29% of the time. In case C at strike 120 even 354 paths gave an interval that held only 18% of the time, because rare paths carry the variance: the kurtosis of the corrections with three controls reaches 36,000 to 107,000 there (`rates.csv`). A practical rule needs a minimum sample size.

## When multilevel starts to pay

Variance steps of one level divided by those of multilevel at a target of 0.001. Above 1, multilevel is cheaper. Ranges run over the strikes where both plans met the bias rule (`summary.csv`).

| Scheme, controls | A | B | C | D |
|---|---:|---:|---:|---:|
| exact variance, none | 1.04 to 3.86 | 1.58 to 5.42 | 1.76 to 8.80 | 4.15 to 13.27 |
| exact variance, geometric put | 1 | 1 | 1 to 1.62 | 1.41 to 3.16 |
| exact variance, three | 1 | 1 | 1 | 1.31 to 2.21 |
| QE, three | 1 | 1 | 0.47 to 1 | 2.38 to 2.90 |

In CPU seconds the gains are a little smaller: 1.28 to 1.96 for exact variances with three controls in D.

## Timing

One thread, `timing-*.json` and `speed.csv`. A variance step in a path with 32 steps per month takes 20 to 21 ns with Euler, 68 to 87 ns with QE and 66 to 103 ns with exact variances. At one step per month the work at each fixing is included, and the figures are 45 to 53, 108 to 127 and 103 to 136 ns.

The timings held the machine lock, but a job of another project loaded the machine by 20 to 25%. The quartile range over seven interleaved rounds is typically 5% to 11% of the median, and at worst 35%. CPU time divided by median wall time lies between 0.93 and 1.14, with a median of 1.02 to 1.03 in each case. Seconds in FINDINGS.md are paths times the measured time per path. Complete runs of 18 plans took 0.92 to 1.14 times that prediction. Predictions below about a millisecond leave out the fixed cost of a call. A first set of timings for A to C ran beside other jobs of this project; it was discarded and repeated.

## Limits

- Weak orders are mostly not resolved for QE and exact variances, because the bias is below the noise (`rates.csv`, `convergence.json`).
- The set of methods was widened to all combinations after the pilots and before any evaluation run.
- The predicted crossovers partly reflect noise in the measured bias.

## Files and commands

`bias/` holds the moments, `pilot-*` the inputs of the plans and `runs-*` every estimate. Each file records its command, seeds, commit and source hashes. Output paths in the commands were rewritten to this folder, and the files were reformatted without changing a value. After later changes to the package, the code still reproduces 765 recorded runs, one for each configuration under 1e6 steps, to 2e-13.

    python benchmarks/heston_bias.py --schemes exact qe euler --output results/heston-mlmc-v1/bias
    python benchmarks/heston_study.py pilot --cases A B C D --output results/heston-mlmc-v1      (then evaluate)
    python benchmarks/heston_convergence.py --output results/heston-mlmc-v1/convergence.json
    python benchmarks/heston_qe_coupling.py --output results/heston-mlmc-v1/qe-coupling.json
    python benchmarks/heston_timing.py --cases A B C D --output results/heston-mlmc-v1
    python benchmarks/heston_report.py --bias results/heston-mlmc-v1/bias --study results/heston-mlmc-v1 --output results/heston-mlmc-v1
    python benchmarks/heston_bias_report.py --input results/heston-mlmc-v1/bias --output results/heston-mlmc-v1/bias.csv
    python benchmarks/heston_figures.py --results results/heston-mlmc-v1
