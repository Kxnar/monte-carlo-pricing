# A fixed split rule on 24 new Asian puts

**The rule missed the 0.005 price RMSE target on three of the 24 new puts.**
Both fitted geometric controls passed on those three. The ordinary Monte
Carlo (MC) control missed on six other puts and the scrambled Sobol control
on one of those six. All three passed on 15 puts. The rule was faster
than both controls on each of the 15.

The [plan](PLAN.md) chose ordinary MC for the smoothed split when volatility
times the square root of maturity was below 0.8. Otherwise it chose the
package's Sobol split with a rotation and wider tails. Only five new puts
met that threshold. The rule used no prices, timings or pilot estimates
to choose the method.

![Times for each new put ordered by volatility times the square root of maturity. The rule missed on N09, N10 and N01.](grid.png)

A [quiet timing repeat](../contract-grid-v2-quiet/FINDINGS.md) kept the
same accuracy results and measured the cost of setup separately.

## What failed

* The rule chose MC for all three misses. On N01, N09 and N10, the pilots
  selected 256, 64 and 128 paths. Their RMSEs rose from 0.00484, 0.00479
  and 0.00492 to 0.00665, 0.00607 and 0.00562 on fresh trials.
* On N23 both controls passed the pilot at 16 paths. Their held-out RMSEs
  were 0.0115 and 0.0158 on a put worth 0.00976. The split passed. We
  withhold time comparisons whenever either side misses.
* The closest passing comparison for the rule was N15, a four-fixing put
  with strike 118.56, volatility 66.2% and maturity 1.33 years. Median
  times were 1.02 ms for the MC split and 2.00 ms for the Sobol control.
  The median paired ratio was 1.96. Across all 20 passing pairs against
  the Sobol control the median ratio was 3.61.
* The rotated split by itself met the target on all 24. Its median ratio
  against the Sobol control was 2.35 over 23 passing pairs. Using rotation
  everywhere would change the rule. We keep all three original misses.

## How to read the tables

The **new** contracts use one random draw in each of 24 equal intervals
of strike, volatility, term and rate, with independent permutations and
two to twelve fixings. The 48 **seen** grid puts and eight **tight** puts
come from the [first study](../contract-grid-v1/FINDINGS.md).
These are development checks. The grid and new panels use an absolute
RMSE target of 0.005, the tight panel 0.0001. All have spot 100.

MC and Sobol in the control column refer to fitted geometric put controls.
The split column distinguishes the fixed rule, the ordinary MC split
(`split`), full Brownian PCA (`Sobol split`) and conditional PCA with
wider tails (`Rotated split`). Each comparison uses its own passing pairs.
The medians for different rows can cover different contracts.

A ratio is control time divided by split time. We take the median over
64 paired trials per contract, then the median and linearly interpolated
10th and 90th percentiles across contracts. A ratio below one is a loss.
The cost table sums setup, regression and budget search over each panel.
These costs are separate from the repeated price times.

| Panel | Control | Split | Both pass | P10 | Median | P90 | Worst | Split slower |
|---|---|---|---:|---:|---:|---:|---:|---:|
| New | MC | Rule | 15/24 | 4.43 | 13.6 | 111 | N24 (2.61) | 0 |
| New | Sobol | Rule | 20/24 | 2.35 | 3.61 | 5.78 | N15 (1.96) | 0 |
| New | MC | split | 15/24 | 4.43 | 12.4 | 38.1 | N24 (2.61) | 0 |
| New | Sobol | Sobol split | 21/24 | 1.26 | 2.14 | 3.35 | N24 (1.17) | 0 |
| New | Sobol | Rotated split | 23/24 | 1.26 | 2.35 | 5.16 | N24 (1.15) | 0 |
| Seen | MC | Rule | 38/48 | 0.785 | 14.6 | 239 | G02 (0.537) | 6 |
| Seen | Sobol | Rule | 43/48 | 2.26 | 3.25 | 5.74 | G43 (1.4) | 0 |
| Seen | MC | split | 38/48 | 0.785 | 10.1 | 43.9 | G02 (0.537) | 6 |
| Seen | Sobol | Sobol split | 44/48 | 1.01 | 1.45 | 2.98 | G02 (0.857) | 5 |
| Seen | Sobol | Rotated split | 43/48 | 0.973 | 1.71 | 3.73 | G02 (0.826) | 5 |
| Tight | MC | Rule | 4/8 | 64.7 | 213 | 282 | T1 (3.57) | 0 |
| Tight | Sobol | Rule | 5/8 | 6.67 | 9.61 | 19.7 | T1 (5.62) | 0 |
| Tight | MC | split | 4/8 | 64.7 | 213 | 282 | T1 (3.57) | 0 |
| Tight | Sobol | Sobol split | 6/8 | 2.69 | 6.18 | 36.7 | T1 (2.05) | 0 |
| Tight | Sobol | Rotated split | 7/8 | 2.83 | 5.79 | 52.5 | T1 (2.08) | 0 |

| Panel | Rule used rotation | All three passed | Rule beat both | Rule missed |
|---|---:|---:|---:|---:|
| New | 5/24 | 15 | 15 | 3 |
| Seen | 8/48 | 37 | 32 | 3 |
| Tight | 0/8 | 3 | 3 | 2 |

| Panel | Method | Exhausted | Holdout misses | Setup (s) | Fit (s) | Search (s) |
|---|---|---:|---:|---:|---:|---:|
| New | MC | 0 | 6/24 | 0.0015 | 0.291 | 35.156 |
| New | split | 0 | 3/24 | 0.0029 | 0.000 | 1.573 |
| New | Sobol | 0 | 1/24 | 0.0323 | 0.735 | 3.745 |
| New | Sobol split | 0 | 2/24 | 0.0323 | 0.000 | 1.270 |
| New | Rotated split | 0 | 0/24 | 0.0307 | 0.000 | 0.621 |
| Seen | MC | 0 | 8/48 | 0.0033 | 0.640 | 96.091 |
| Seen | split | 0 | 3/48 | 0.0055 | 0.000 | 8.037 |
| Seen | Sobol | 0 | 2/48 | 0.0680 | 1.290 | 6.467 |
| Seen | Sobol split | 0 | 2/48 | 0.0641 | 0.000 | 2.644 |
| Seen | Rotated split | 0 | 3/48 | 0.0515 | 0.000 | 1.217 |
| Tight | MC | 0 | 2/8 | 0.0005 | 0.103 | 69.871 |
| Tight | split | 0 | 2/8 | 0.0009 | 0.000 | 0.255 |
| Tight | Sobol | 0 | 1/8 | 0.0104 | 1.060 | 4.711 |
| Tight | Sobol split | 0 | 1/8 | 0.0111 | 0.000 | 0.319 |
| Tight | Rotated split | 0 | 0/8 | 0.0083 | 0.000 | 0.186 |

## What changed on the contracts seen in v1

The rule lost to the MC control on G01, G02, G05, G13, G14 and G26.
The worst was G02, a six-month put with strike 60, volatility 20%, rate
5% and twelve fixings. At 16 paths the split took 142 µs against 76 µs,
about 1.86 times as long. The price is below the tolerance. At the other
extreme, the MC split lost to the Sobol control on all eight two-year,
80% volatility puts. The rule used rotation on all eight and won all eight.
On G23, the largest loss in v1, the Sobol control took 1.37 ms, the
ordinary split 7.81 ms and the rotated split 0.449 ms.

At the tighter target T4 and T5 missed with the rule. On T8, the original
monthly example, 1,024 ordinary split paths passed. The MC control missed
at 2,097,152 paths. In v1 the opposite method missed. Pilot selection
near the boundary varies with the seeds. The budget ladder cannot establish
a minimum time for a given true error.

## Per-call cost

The [profile](profile.json.xz) covers G01, G23 and T8 before changes.
On T8 at 16 paths the split spent 269 µs of 439 µs evaluating the
conditional remainder, including 150 µs finding the band. The known part
took 62 µs. The Sobol control spent 364 µs in the inverse normal transform
across four sets. Profiling adds overhead. We timed old and new calls
separately without the profiler.

[Prepared prices](../../mcpricing/prepared.py) reuse drifts, standard
deviations, known means, rotations and Sobol rows. Small scrambled sets
share an inverse normal and payoff call while retaining independent
random streams. Both controls get those changes where applicable. For
the split we also reuse the conditional direction and upper edge, and
evaluate all six quadrature nodes together for small arrays. The rotated
variant integrates out one coordinate and widens up to two remaining
coordinates by 1.3 with likelihood weights, as in
[smooth_qmc.py](../../mcpricing/smooth_qmc.py).

Each entry below is the median of three contract-level ratios of original
to prepared time. Each contract used 32 pairs with alternating order and
a fixed slope of one for the controls. The old rotated call also computes
an interval. All prepared calls return prices only. The largest absolute
price difference over the [1,920 pairs](compare.json.xz) was 3.55 × 10⁻¹⁵,
below the prespecified 10⁻¹⁰ tolerance.

| Method | 16 paths | 64 | 256 | 1,024 |
|---|---:|---:|---:|---:|
| MC | 1.64 | 1.62 | 1.52 | 1.38 |
| split | 2.29 | 2.22 | 1.97 | 1.60 |
| Sobol | 2.93 | 2.87 | 2.69 | 2.48 |
| Sobol split | 4.11 | 3.93 | 3.59 | 2.98 |
| Rotated split | 4.11 | 4.08 | 3.65 | 2.46 |

## Measurement

* All five methods ran again with root seed 16180339. We doubled total
  paths from 16 to at most 2²³ and froze the first budget whose RMSE
  passed on 32 pilot prices. Each held-out price used a fresh seed.
  We kept the same streams within each sampler and reversed the timing
  order on alternate trials after a warm-up. Every method found a budget.
* The MC slope used 65,536 independent fit paths. The Sobol slope used
  32 independent scrambled set means per candidate set size. Each Sobol
  price used four independent sets. Setup, fitting and pilot prices are
  paid separately. Timings describe repeated pricing of a fixed contract.
* RMSE uses the [independent arithmetic recursion](../../docs/REFERENCE_PRICES.md).
  The largest refinement changes including Greeks were 4.26 × 10⁻¹⁴
  on new puts and 7.49 × 10⁻¹³ overall. These are numerical checks.
  No reference was excluded.
* Ryzen 7 5700U, Linux, Python 3.13.13, float64 NumPy 2.5.5, one thread.
  One-minute load before recorded study calls ranged from 1.162 to
  2.497, median 1.58. We resumed from the journal during T3 to share
  the lock. Completed calls were retained. One interrupted call restarted
  with the same seed.

[Contracts, budgets, errors and times](contracts.csv) · [Individual trials](runs.json.xz) · [Reproduce](../REPRODUCE.md#contract-grid-v2)
