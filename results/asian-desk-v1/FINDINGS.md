# Inconclusive at a 10% markup

The daily-hedged BTC and ETH desk lost **14.04 USDT** on 192 held-out puts at a hypothetical 10% markup. The estimated break-even markup was **11.84% above the model price**, but the 95% block interval of **2.97% to 21.41%** straddles 10%, so the [planned test](PLAN.md) cannot settle whether that markup covers costs.

![Settled P&L at zero, 10% and 25% markup ends at −90.25, −14.04 and +100.28 USDT.](settled.svg)

Each Monday the desk sold one 100 USDT put on each coin. The strike was the entry price.
The payoff used the average of the next four Monday prices. The desk estimated volatility
from the last 30 daily returns, held it fixed and traded each day's delta an hour after
observing the price. It spent **131.07 USDT** on execution and financing against
**40.82** of gross P&L at model prices. The assumed markup added 76.21.

**The buyer is hypothetical.** There is no published price here for these Asian puts
and no evidence anyone would have accepted the quote. The fills, costs, borrow
availability and collateral policy are assumptions too.

## Which quotes covered costs?

Break-even is the loss at model prices divided by total model premiums. A negative
number means the desk could have given a discount. Larger premiums have more weight.
The year is the year of sale. The last entries were on 25 November 2024 in development
and 2 November 2026 in the test.

| Entry year | Mondays | BTC | ETH | Both |
|---|---:|---:|---:|---:|
| 2023, from September | 17 | 23.80% | 27.80% | 25.88% |
| 2024 | 48 | 13.02% | 16.03% | 14.66% |
| 2025, test | 52 | 17.94% | 8.44% | 11.84% |
| 2026, test | 44 | 15.01% | 9.53% | 11.84% |
| **Test** | **96** | **16.59%** | **8.87%** | **11.84%** |

The pooled estimate barely moved between test years. The difference between markets
was much larger. The entire history covers only about three years, including
development, and BTC and ETH tend to move together. The 96 test weeks contain
only 24 non-overlapping four-week horizons
and about **7.4 thirteen-week blocks**. Even those can share a volatility regime.
The 10,000 circular bootstrap draws resample whole weeks in blocks, keeping both coins
together. Eight-week blocks gave 3.39% to 21.44% and 26 weeks gave 3.75% to 20.30%.
None settles the 10% question. The intervals cannot capture a crash absent from the sample.

## Did the options market help?

On the **186 matched trades**, switching to Friday's Binance options volatility index
(BVOL) cut daily-hedged break-even from 12.40% to 6.97%. But the desk asked for an
extra **0.257 USDT per contract** and kept only **0.199** more after hedging
(95% paired interval −0.140 to +0.491). Holding the sale price fixed, switching deltas
**cost 0.058** on average (−0.126 to +0.004). The improved quote result depended on
collecting a higher premium. BVOL measures 30-day implied volatility across strikes,
not the price of an Asian put.

Here are all six books. Cash columns use USDT. Drawdown and P&L use the 10% markup.
Each row is a separate experiment.

| Volatility | Hedge | Dev break-even | Test break-even (95%) | Test P&L at 10% | Drawdown at 10% |
|---|---|---:|---:|---:|---:|
| Trailing | None | −38.89% | 22.24% (−26.43 to 74.79) | −93.27 | 216.19 |
| Trailing | Daily | 16.97% | 11.84% (2.97 to 21.41) | −14.04 | 32.35 |
| Trailing | Band | 17.36% | 12.19% (3.15 to 21.51) | −16.67 | 35.31 |
| BVOL | None | −47.31% | 16.01% (−30.11 to 63.88) | −47.43 | 207.42 |
| BVOL | Daily | 2.28% | 6.97% (−0.38 to 14.01) | +23.90 | 31.09 |
| BVOL | Band | 2.94% | 7.36% (0.21 to 14.37) | +20.81 | 33.73 |

- **Trading less** cut trailing-model orders from 27.8 to 11.1 per contract.
  The band skipped changes up to 0.049 units. Net P&L fell 0.014 per put
  (paired interval −0.085 to +0.046).
- **Leaving the puts unhedged** looked best in development. In the test the
  trailing book's per-trade standard deviation rose from 1.79 hedged to 6.71
  unhedged. Drawdown at the assumed markup grew from 32.35 to 216.19.
- **Capital** peaked at 800 of strike collateral and 435.15 of gross short
  exposure for the primary book. Exposure is measured after fills and is not
  additional posted capital. Short proceeds earn nothing. Drawdown uses daily
  model marks from zero, including open puts, with final liquidation posted by
  the following midnight. At zero markup the primary drawdown was 90.27.
  No intraday margin calls or forced liquidation are modelled.
- **Crash exposure** mattered. The eight puts open on 10 October 2025 lost
  16.00 combined at the 10% markup over their full lives. The chart groups
  four weekly expiries per step. Drawdown also includes open positions.

## Where the money went

For a short put, the six-hour hedge error is delta times the spot move less
the change in the option's value. On ordinary steps, half the opening gamma
times forecast minus realised squared price movement estimates the volatility
contribution. The remainder closes that approximation exactly. Large moves
get their entire six-hour error in a separate bucket. The timing line replaces
the six-hour hedge with the actual delayed daily hedge.

| Primary test book | USDT |
|---|---:|
| Forecast variance less realised variance on ordinary steps | +151.57 |
| Higher-order and time-step remainder | +1.49 |
| Large moves, above three model standard deviations | −103.44 |
| Difference in hedge gains | −8.80 |
| **Before costs** | **+40.82** |
| Fees at 10 bp and half-spread at 2 bp | −44.07 |
| Strike funding at 5% and short borrow at 3% per year | −87.00 |
| **At the model price** | **−90.25** |
| Assumed 10% markup on 762.13 of premiums | +76.21 |
| **After markup** | **−14.04** |

The same gross result comes from 762.13 of premiums minus 857.97 of payouts
plus 136.66 of hedge gains. Large moves are a proxy. The 623 flagged steps
include repeated exposure through overlapping contracts. This decomposition
cannot distinguish jumps from fast diffusion. Doubling all costs at the same
holdings raises break-even to **29.04%**. Funding alone cost more than the gross gain.

## Evidence and limits

- The [plan](PLAN.md), [input hashes and publication timestamps](archives.csv)
  and pricing code were frozen before the single holdout run. This is a
  retrospective split. The historical events were already public. No model
  or hedge was selected on the test. The [book totals](books.csv) and chart
  come from the original run. Only the reporting format changed.
- Data from [Binance Vision](https://data.binance.vision/), downloaded 27 December 2026.
  Every hourly open matched the 15-minute file. The
  [published correction log](https://github.com/binance/binance-public-data#updates)
  lists no corrections to the study period. These unadjusted first trades were
  observable on the day. The two archive frequencies share a source and cannot
  rule out silent revisions. Friday BVOL files had to predate Monday's quote.
  Missing files excluded 22 and 29 December 2025 and 5 January 2026 from BVOL
  only. No forward fill. The trailing book used all dates.
- **Heston was excluded.** The public BTC and ETH hourly option summaries in this archive stop
  on 23 October 2023. One index level cannot identify five parameters.
  The [plan](PLAN.md) records the other data sources ruled out on reuse grounds.
- **Checks.** On 32,768 no-cost GBM paths (seed 314159, 60% volatility)
  the zero-markup means for weekly, daily and six-hour hedges were −0.0284,
  −0.0078 and −0.0006, with standard errors 0.0121, 0.0046 and 0.0023.
  Standard deviations fell from 2.182 to 0.832 to 0.417. This diagnostic
  interpolates deltas and trades immediately. Historical trades use direct
  quadrature and delayed execution. An initial development run failed because
  it passed six-hour marks into the daily ledger. After aligning the grids
  both development passes agreed to rounding. The tests perturb future prices,
  check cash and inventory independently and compare a finer pricing grid.
  The local ledger components reconcile within 0.000000001 USDT per trade.

## Reproduce

Run from the repository root with Python 3.12 and an empty replay directory.
The download command checks the archives against the saved hashes. All remaining
commands work offline. Keep the raw files, trade ledgers and full JSON reports
local. An individual premium could reveal an index observation, and the JSON
includes the full worst trade for each book.

```sh
python -m pip install . -r requirements-reproduce.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cache="$HOME/.cache/asian-desk-v1"
study="$PWD/results/asian-desk-v1"
nice -n 15 python benchmarks/asian_data.py "$cache/raw"
nice -n 15 python benchmarks/run_asian_desk.py "$cache/raw" dev "$cache/replay"
nice -n 15 python benchmarks/run_asian_desk.py "$cache/raw" test "$cache/replay"
(cd "$cache/replay" && sha256sum -c "$study/replay.sha256")
python benchmarks/asian_report.py "$cache/replay"
cmp "$cache/replay/books.csv" "$study/books.csv"
cmp "$cache/replay/settled.svg" "$study/settled.svg"
python -I -m unittest discover -s tests -p test_asian_desk.py
```

[SHA-256 hashes](replay.sha256) cover whole files from Python 3.12.16 and
NumPy 2.3.5. Other builds can produce different bytes from floating-point
rounding, line endings or version metadata. The report command independently
checks the cash identities and both primary intervals from the local ledgers
before writing the rounded book totals and trailing-volatility figure.

For each sale add `variance`, `remainder`, `jump`, `timing`, `fee`, `spread`,
`funding` and `borrow` for `net`. Add 10% of `premium` for `net10`.
The local summaries include worst losses and dates, bootstrap intervals,
stress cases, paired differences and source hashes.

## Data and reuse

Derived from [Binance Vision](https://data.binance.vision/) under the
[dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)
and [publication guidance](https://github.com/binance/binance-public-data/blob/master/FAQ.md).
The derived results in this directory are excluded from the repository MIT
licence and licensed under [CC BY-NC-SA 4.0](LICENSE.md).
