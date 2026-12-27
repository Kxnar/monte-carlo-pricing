# I could fit seven mornings. The next day was harder.

[Turn the surfaces](https://kxnar.github.io/monte-carlo-pricing/demo/surface/) · [Frozen plan](PLAN.md) · [All fits and checks](checks.json) · [August pilot](../btc-surface-v1/FINDINGS.md)

I fitted six models to ten mornings of Bitcoin options. I kept 169 strikes
out of the fits. **SVI put 111 of the 169 prices inside the spread.**
It passed both daily tests seven times. I wanted eight. Bates had the
smallest pooled error, 2.71 volatility points, and passed four times.
**No model met the target across dates or overnight.**

I treated a morning as a pass if at least half the prices were inside
the spread and the root mean squared error against mid implied volatility
was at most three percentage points, with at least eight test strikes.
I also required a lower pooled error than both simple smile benchmarks.
Each withheld strike gets equal weight in the pooled RMSE.

| Model | Same day RMSE | Inside / 169 | Pass / 10 | Overnight RMSE | Inside / 79 | Pass / 5 |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 7.255 | 18 | 0 | 7.639 | 5 | 0 |
| Quadratic | 3.250 | 59 | 2 | 3.113 | 28 | 1 |
| Linear | 4.475 | 85 | 3 | 4.179 | 24 | 0 |
| SVI | 3.262 | 111 | 7 | 3.357 | 33 | 1 |
| Heston | 3.759 | 39 | 0 | 4.226 | 20 | 0 |
| Bates | 2.709 | 77 | 4 | 2.897 | 27 | 0 |

## What went wrong in August?

I went back to the [two development dates](../btc-surface-v1/FINDINGS.md).
On 15 August, two wide books drove much of the miss. Scoring the original
fit on the ten withheld books with an IV spread of at most two points
cut RMSE from 5.77 to 1.53. Only two of those ten prices were inside.
On 18 August, the same restriction left 11 books, 6.98 points of error
and no prices inside. I kept the original filters for the new dates.

I tried three more [diagnostics](../../benchmarks/btc_diagnosis.py).

* I took the median forward from the three tightest training parity
  intervals per expiry. The largest forward changes were 1.7 and 107.2
  basis points. Errors went from 5.77 to 5.75 and from 7.12 to 9.11.
  On the second morning four of 60 training pairs excluded the original
  forward at their quoted spreads. The books may be stale or asynchronous.
* I refitted Heston using even the withheld observations. Its in-sample
  errors on all 44 and 55 strikes were still 3.85 and 6.77 points.
  More strikes from those chains alone did little to fix the shape.
* In a follow-up on August only, I raised the vol-of-vol ceiling from 4
  to 12. Errors fell to 3.11 and 2.92. Mean reversion hit its cap of 20
  both times and only three prices per day landed inside. The original
  bounds explain part of the gap. I cannot conclude that jumps are
  necessary. The locked comparison below retains the original bounds.

In development SVI scored 0.81 and 1.35, and Bates scored 1.84 and 4.23.
That gave me a reason to try both. SVI lets each expiry have its own
shape. Bates adds independent jumps to Heston and gives me paths for
the Asian put. I only used August for development.

## Which strikes did I hide?

I used the hour labelled 12 in Binance Vision's BTCUSDT end-of-hour
summaries. I assumed noon UTC, 08:00 UTC expiry, ACT/365, zero discounting
and a European payoff at the terminal index. This ignores the final
settlement averaging window and fees. I hid both sides of listed strikes
3, 7, 11, … within each expiry before estimating the forward from the
median of strike plus call mid minus put mid. I then applied the
[original filters](../btc-surface-v1/PLAN.md) to the out-of-the-money leg.
That left 491 training observations. Some test strikes lie beyond the
last training strike. The dates are selected pairs and can share contracts.

Cells give RMSE in volatility points and the number inside the spread.
I measured the morning range as high divided by low minus one over the
first twelve hourly spot bars. June 10, 21, 22 and October 16 were stressed
(2% or more). October 17 was intermediate. The other five were calm
(1% or less). Each range and all exclusions are in [checks.json](checks.json).

| 2023 | Fit / test | Flat | Quad | Linear | SVI | Heston | Bates |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 Jun | 54 / 17 | 4.28 (3) | 1.35 (11) | 1.61 (8) | 1.06 (12) | 1.84 (5) | 1.80 (8) |
| 11 Jun | 46 / 16 | 6.51 (3) | 1.38 (10) | 1.65 (10) | 1.13 (10) | 3.33 (5) | 1.96 (10) |
| 21 Jun | 43 / 14 | 6.41 (0) | 1.78 (4) | 3.48 (6) | 1.48 (5) | 2.62 (4) | 1.33 (8) |
| 22 Jun | 38 / 13 | 10.31 (0) | 2.24 (1) | 2.51 (6) | 0.64 (10) | 5.52 (3) | 1.36 (6) |
| 15 Jul | 43 / 16 | 9.11 (1) | 2.49 (6) | 4.32 (4) | 1.42 (8) | 4.26 (2) | 1.59 (10) |
| 16 Jul | 35 / 13 | 5.17 (1) | 1.63 (5) | 3.14 (4) | 1.71 (7) | 2.69 (3) | 2.17 (5) |
| 2 Sep | 67 / 23 | 7.72 (3) | 5.15 (5) | 7.27 (7) | 5.80 (12) | 4.35 (2) | 4.04 (5) |
| 3 Sep | 53 / 18 | 7.44 (2) | 6.48 (2) | 8.72 (8) | 6.87 (12) | 4.71 (4) | 5.20 (5) |
| 16 Oct | 56 / 20 | 7.35 (1) | 1.85 (9) | 1.02 (18) | 1.09 (18) | 3.41 (6) | 1.97 (12) |
| 17 Oct | 56 / 19 | 6.59 (4) | 1.53 (6) | 0.76 (14) | 0.48 (17) | 3.31 (5) | 1.32 (8) |

The two calm September mornings contributed **90% of SVI's squared
error**. In fact, the quadratic just beat SVI on pooled RMSE. On the 50
withheld strikes below the forward with less than 60 days left, mean
absolute errors were 6.94 for flat, 2.48 for quadratic, 3.12 for linear,
1.94 for SVI, 3.34 for Heston and 2.01 for Bates.

## If I left the fit alone overnight

I used yesterday's parameters with today's remaining time and forwards
from today's training pairs. I scored the same withheld books as in the
table above. A strike hidden today could have been visible yesterday.
This tests whether the fitted shape lasts when I update the forward.
It says little about predicting spot or trading at the displayed prices.

| 2023 | Test | Flat | Quad | Linear | SVI | Heston | Bates |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 Jun | 16 | 6.51 (3) | 1.65 (8) | 1.62 (6) | 1.11 (11) | 3.17 (4) | 2.10 (5) |
| 22 Jun | 13 | 10.73 (0) | 2.85 (3) | 4.01 (1) | 2.53 (2) | 6.40 (2) | 2.11 (4) |
| 16 Jul | 13 | 5.17 (1) | 1.77 (5) | 3.26 (2) | 2.24 (6) | 2.31 (5) | 2.20 (6) |
| 3 Sep | 18 | 7.32 (1) | 4.82 (7) | 6.99 (8) | 5.80 (8) | 4.17 (4) | 4.20 (7) |
| 17 Oct | 19 | 7.69 (0) | 2.88 (5) | 2.41 (7) | 2.48 (6) | 4.21 (5) | 2.85 (5) |

I wanted four passes in five pairs. Only SVI and the quadratic passed
even once, both on 11 June. Bates still had the lowest pooled error.
Its predictions missed too many spreads to pass on any morning.

## The same four-week put

The payoff is the positive part of 100 minus the arithmetic average of
four weekly fixings. Spot is 100 and carry is zero. Prices are in USDT.
I changed all the fitted parameters when I switched models, so the
difference includes the refit as well as the jumps.

| 2023 | Flat | Heston (SE) | Bates (SE) | Bates − Heston | Bates − flat |
|---|---:|---:|---:|---:|---:|
| 10 Jun | 3.3608 | 3.0248 (0.00078) | 2.9435 (0.00091) | -0.0813 | -0.4173 |
| 11 Jun | 3.3636 | 2.9727 (0.00087) | 2.8866 (0.00137) | -0.0861 | -0.4770 |
| 21 Jun | 4.1117 | 3.9470 (0.00096) | 3.8155 (0.00130) | -0.1315 | -0.2962 |
| 22 Jun | 4.2137 | 4.1238 (0.00100) | 3.9528 (0.00119) | -0.1710 | -0.2610 |
| 15 Jul | 3.3395 | 2.9029 (0.00069) | 2.8820 (0.00064) | -0.0209 | -0.4574 |
| 16 Jul | 3.3383 | 2.8424 (0.00076) | 2.8740 (0.00086) | +0.0316 | -0.4643 |
| 2 Sep | 3.1389 | 2.5868 (0.00060) | 2.5751 (0.00086) | -0.0117 | -0.5638 |
| 3 Sep | 3.1918 | 2.7103 (0.00059) | 2.9145 (0.00053) | +0.2042 | -0.2772 |
| 16 Oct | 3.2003 | 2.6262 (0.00073) | 2.5973 (0.00086) | -0.0289 | -0.6030 |
| 17 Oct | 3.4059 | 2.8950 (0.00079) | 2.8263 (0.00088) | -0.0687 | -0.5796 |

Bates priced the put below flat volatility on all ten days. Relative to
Heston, the difference changed sign. The biggest increase came on
3 September, when two Bates starts exhausted their evaluation budgets,
including the one with the lowest training loss. I kept it. Heston hit
the vol-of-vol cap every day. Bates also hit limits, including a jump
standard deviation of 0.01 on 3 September. I would be careful interpreting
the fitted jump intensities.

Flat uses the project's convolution reference. For Heston and Bates I
simulated 65,536 paths with exact variance transitions. Given the number
of jumps in each week, their sum in log price is normal. I included that
mean and variance in the weekly returns and subtracted the compensating
drift. I priced the geometric put by Fourier inversion and simulated the
arithmetic minus geometric payoff on the same paths. The largest move from
either coarser grid (4 or 16 steps a week) to 64 was below 0.00010. Standard
errors in parentheses measure sampling only. SVI gives no path law on its
own. I had no Asian market prices to judge which valuation was better.

## Checks and reproduction

* I compared all 660 selected vanilla premiums with QuantLib 1.43. The
  maximum absolute differences in forward units were below 2 × 10⁻¹⁵ for
  Heston and 4 × 10⁻¹² for Bates. I scaled variance, mean reversion,
  vol of vol and jump intensity to a one-year QuantLib clock. Setting the
  jump rate to zero reproduced Heston on the synthetic grid.
* On 90 QuantLib premiums the largest relative parameter error was below
  10⁻⁹. With uniform noise of ±0.6 volatility points it rose to 8.58%,
  21.76% and 5.88% for seeds 71, 72 and 73. Jump intensity moved most on
  the worst seed. Independent noise misses common errors across a book.
* The [SVI fit](../../benchmarks/btc_models.py) penalises negative
  [density](https://arxiv.org/abs/1204.0646) and calendar crossings.
  On the 71 × 25 grid the flat, SVI, Heston and Bates fits passed checks
  on call bounds, slopes, convexity and calendars. The quadratic failed
  on every date. Grid checks can miss violations between nodes. Linear
  interpolation is a scoring baseline only. Its knots are market values,
  so I left it off the chart.

I committed the plan and scoring code at `0c6bd97` before opening these
chains. The first run stopped during 16 July before writing scores. I
replayed the unchanged calculation in date pairs, saving each completed
date locally. I used Python 3.13, NumPy 2.5.5, SciPy 1.18.1 and QuantLib
1.43. From the checkout, after reviewing the terms below, run

```sh
python -m pip install '.[reference]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.btc_diagnosis ../btc-books
python -m benchmarks.btc_surface_v2 ../btc-books local-results/btc-v2
python -I -m unittest discover -s tests -p 'test_btc_surface*.py'
```

The [runner](../../benchmarks/btc_surface_v2.py) checks [20 hashes](archives.sha256).
Compare checks.json and models.js with the saved report and
[chart](../../demo/surface/models.js), allowing for solver and floating
point differences. The chart samples three fitted models at regular
log strikes between −0.20 and 0.20. Some wings extend beyond the quotes.

## Data and reuse

I used [Binance Vision](https://data.binance.vision/) under its
[dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).
[FAQ 15–16](https://github.com/binance/binance-public-data/blob/master/FAQ.md)
says “Non-commercial publication of aggregate statistics and charts is
permitted” subject to conditions including free access, no ads, no paywall
and no sales or lead generation. I found no clear permission to publish
individual exchange quotes. I kept the archives local.

Credit **Binance Vision** for the source. The filtered, transformed
research results, fitted model charts and screenshots are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The independent code uses the repository's MIT licence. No endorsement
is implied.
