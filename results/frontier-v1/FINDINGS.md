# Error against time

**The textbook control variate is enough down to an error of about 0.001, which it reaches within 0.6 s in five of six contracts. For an error of 0.0001 the smoothed split is 60 to 5,000 times faster. Under Black-Scholes neither is needed: a deterministic recursion is within 1e-9 after 2 to 14 ms.**

Six arithmetic Asian puts on a spot of 100 are priced from nothing, one thread, everything in NumPy. The time includes the exact means, the pilot that fits the control and the simulation. The error is the root mean square of (estimate − deterministic price) over 32 independent runs.

![Error against time for six contracts](frontier.svg)

## Seconds to a given error

Brackets mean more than the 65,536 paths that were run: the error is extended as 1/√paths and the time in proportion. Every method runs at least 1,024 paths, so short times repeat.

| Contract | Price | Error | Plain | Textbook control | Three controls | Split | Split, smoothed | Smoothed, Sobol' | Recursion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Black-Scholes, 12 dates, K = 100 | 4.0368 | 0.01 | (0.078) | 0.006 | 0.0059 | 0.00048 | 0.0015 | 0.0053 | 0.0016 |
| Black-Scholes, 12 dates, K = 100 | 4.0368 | 0.001 | (7.8) | 0.011 | 0.0094 | 0.00048 | 0.0015 | 0.0053 | 0.0016 |
| Black-Scholes, 12 dates, K = 100 | 4.0368 | 0.0001 | (782) | (0.47) | (0.34) | 0.012 | 0.0015 | 0.0053 | 0.0016 |
| Black-Scholes, 12 dates, K = 100 | 4.0368 | 0.00001 | (over 1 h) | (46) | (34) | (1.2) | 0.07 | 0.0053 | 0.0016 |
| Black-Scholes, 52 dates, high volatility, K = 100 | 16.3122 | 0.01 | (3.6) | 0.051 | 0.043 | 0.0016 | 0.0051 | 0.01 | 0.014 |
| Black-Scholes, 52 dates, high volatility, K = 100 | 16.3122 | 0.001 | (365) | (2.7) | (2.1) | (0.15) | 0.042 | 0.01 | 0.014 |
| Black-Scholes, 52 dates, high volatility, K = 100 | 16.3122 | 0.0001 | (over 1 h) | (263) | (204) | (15) | (4.3) | 0.013 | 0.014 |
| Black-Scholes, 52 dates, high volatility, K = 100 | 16.3122 | 0.00001 | (over 1 h) | (over 1 h) | (over 1 h) | (1,527) | (432) | 0.13 | 0.014 |
| Heston B, K = 100 | 3.3684 | 0.01 | (0.58) | 0.031 | 0.031 | 0.0081 | 0.0093 | 0.022 | 0.21 |
| Heston B, K = 100 | 3.3684 | 0.001 | (58) | (0.17) | 0.06 | 0.0081 | 0.0093 | 0.022 | 0.21 |
| Heston B, K = 100 | 3.3684 | 0.0001 | (over 1 h) | (15) | (2.9) | 0.069 | 0.0093 | 0.022 | 0.88 |
| Heston B, K = 100 | 3.3684 | 0.00001 | (over 1 h) | (1,454) | (286) | (6.1) | (0.19) | 0.05 | 0.88 |
| Heston B, K = 80 | 0.2243 | 0.01 | 0.037 | 0.033 | 0.033 | 0.014 | 0.015 | 0.028 | 0.22 |
| Heston B, K = 80 | 0.2243 | 0.001 | (3.7) | 0.095 | 0.077 | 0.018 | 0.015 | 0.028 | 0.22 |
| Heston B, K = 80 | 0.2243 | 0.0001 | (367) | (6) | (4.3) | (0.56) | 0.08 | 0.038 | 0.9 |
| Heston B, K = 80 | 0.2243 | 0.00001 | (over 1 h) | (594) | (422) | (55) | (6.7) | not reached | 0.9 |
| Heston C, K = 100 | 3.2841 | 0.01 | (0.88) | 0.032 | 0.029 | 0.01 | 0.011 | 0.024 | 0.89 |
| Heston C, K = 100 | 3.2841 | 0.001 | (88) | (0.56) | 0.04 | 0.01 | 0.011 | 0.024 | 0.89 |
| Heston C, K = 100 | 3.2841 | 0.0001 | (over 1 h) | (54) | (1.1) | 0.079 | 0.011 | 0.024 | 4.6 |
| Heston C, K = 100 | 3.2841 | 0.00001 | (over 1 h) | (over 1 h) | (111) | (7) | 0.13 | 0.13 | 4.6 |
| Heston C, K = 80 | 0.7924 | 0.01 | (0.24) | 0.035 | 0.034 | 0.02 | 0.021 | 0.034 | 0.9 |
| Heston C, K = 80 | 0.7924 | 0.001 | (24) | (0.27) | 0.11 | 0.025 | 0.021 | 0.034 | 0.9 |
| Heston C, K = 80 | 0.7924 | 0.0001 | (2,372) | (24) | (7.8) | (0.7) | (0.21) | not reached | 4.3 |
| Heston C, K = 80 | 0.7924 | 0.00001 | (over 1 h) | (2,365) | (778) | (68) | (19) | not reached | 4.3 |

The simulation times that depend on the error carry a statistical uncertainty of about ±30% (95%), because each method's error is itself estimated from 128 runs.

## What this shows

- **At an error of 0.01 the choice hardly matters.** Textbook control and split both need under 0.06 s. For the control, 81 to 95% of the time up to 4,096 paths is set-up: a pilot of 16,384 paths and, under Heston, a Fourier integral.
- **The split needs no pilot.** Its coefficient is known to be 1, so the smoothed version has finished 1,024 paths before the control has finished its set-up in every contract. Fixing the control's coefficient as well would save its pilot, but not the paths it needs at small errors.
- **A smoothed path costs 1.6 to 1.7 times as much under Heston**, and 4.6 to 6.1 times under Black-Scholes, where simulating the path itself is cheap. It more than pays: variance times path time is 61 to 43,000 times lower than for the textbook control.
- **The recursion wins at high accuracy.** Under Heston it overtakes the smoothed split below an error of 2e-6 to 3e-5, at 0.9 s (B) or 4.5 s (C). It also has more settings to get wrong.

## Where the methods lose

- **Sobol' points do not always help.** They win clearly under Black-Scholes, about 300 times faster at an error of 0.0001 in the 52-date case. For the Heston C put struck at 80 they are no better than random points.
- **Time stepping sets a floor.** Heston uses one variance step per month. In the Sobol' runs of C, K = 100, the mean error is −6.8e-6 ± 1.0e-6, so more points stop helping near 1e-5. The [bias study](../split-v1/FINDINGS.md) finds the same size.
- **High volatility is hard for every simulation.** With 52 dates over two years at 45% volatility the smoothed split needs about 4 s for an error of 1e-4. The recursion takes 14 ms.

## How it was run

- Grid fixed before the run: 6 simulation methods, 4 budgets (2^10 to 2^16 paths), 32 runs each, and 5 recursion settings with 5 runs each, in a random order. All 793 runs per contract are recorded.
- Desktop PC with an Intel Core i9-10900K, Windows, one BLAS thread, on 25 December 2026. Before each contract the load from other programs was 8 to 28%. CPU and wall-clock seconds agree to within 1% over each contract, so the runs rarely waited for a core.
- Pilot and evaluation use separate random streams. The references are accurate to between 3e-12 and 3e-8 ([how they were checked](../../docs/REFERENCE_PRICES.md)).

```sh
python benchmarks/frontier.py run --output results/frontier-v1
python benchmarks/frontier.py targets --output results/frontier-v1
python benchmarks/split_figures.py --frontier results/frontier-v1
```
