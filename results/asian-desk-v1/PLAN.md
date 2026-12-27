# Would a small Asian put desk have covered costs?

Frozen before calculating any returns, prices or P&L. This is a retrospective
experiment. The historical crashes are public knowledge. Only archive coverage,
file schemas and terms were checked to select the sample. No live orders.

## Primary decision

Sell one put per market per Monday for 100 USDT strike notional each, without
compounding. The primary book uses trailing volatility and daily hedging.
Report the **signed** uniform extra premium required to break even,
−sum(net P&L at model) / sum(model premiums), as a percentage of premium.
Also report each market and entry year. Negative means room for a discount.
At the assumed **10%** quote uplift, call it yes only if the entire pooled
95% interval is below 10%, no if entirely above, otherwise inconclusive.
Show 0%, 10% and 25% cash outcomes. These are hypothetical sales. There is
no evidence of a client willing to pay any of those prices.

- Development entries 2023-09-04 through 2024-11-25. Hold out 2025-01-06
  through 2026-11-02 inclusive, spanning the October 2025 sell-off. Finish
  development maturities before test entries. Use all Mondays, UTC, 365 days,
  no trading holiday filters. Freeze code and data hashes before one test run.
  Log failures. No tuning to test results.
- Use the paired two-market weekly cohorts, including both legs of every
  comparison, in 10,000 circular moving-block bootstrap samples (NumPy
  default_rng seed 271828, 13 weeks, truncate to length, percentile limits).
  Show 8 and 26 weeks too. Report number of horizon and block equivalents.
  No independence assumption across markets. Intervals describe sampling
  uncertainty conditional on these regimes, costs and hypothetical sales.

## Information set

Use the two original Binance Vision BVOL markets, BTC/USDT and ETH/USDT.
Take raw spot first trades of UTC hours (monthly 1h klines), cross-check
against corresponding shorter bars, stop on disagreement and check published
archive corrections. Use event prices observable in real time, never adjusted
data, whole-day statistics at the open or hindsight calendar exclusions.
Repackaged bars are not a tick-by-tick vintage guarantee. Use August 2023 for
warmup. Pin downloads by SHA-256. Publish only analytical results.

Compare the annualised sample SD of the last 30 daily log returns ending at
entry with the last published observation in the preceding Friday's
[options index](https://www.binance.com/en/support/faq/detail/f57e2594db3245d59cb538effe432d0d)
file (BVOL, percentage units). Require archive publication before entry.
If unavailable, record that gap and compare on paired available dates only,
keeping all trailing trades. Freeze each volatility for the contract.
A single 30-day index cannot identify a Heston surface. The public
EOHSummary bid/ask files for both coins end on 2023-10-23. Exclude Heston
unless a freely usable contemporaneous surface covers the full experiment.

[Binance Vision terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md)
v1.1 and [FAQ](https://github.com/binance/binance-public-data/blob/master/FAQ.md)
permit this non-commercial open educational evaluation and publication of
research statistics with attribution and share-alike. Apply
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
to the derived study outputs. No raw bars or volatility feed. Declined
[Cboe](https://www.cboe.com/terms) index history and
[Deribit](https://insights.deribit.com/exchange-updates/deribit-updates-terms-of-service-as-of-29-january-2021/)
given limits on reuse or publication of derived data.

## Book and risks

Quote at Monday 00:00 after observing spot, ATM, with four equally weighted
weekly fixings in arrears at 00:00, cash pay at day 28. Use the existing
arithmetic GBM recursion with zero carry, updating the effective strike
and fixing weight. Recompute the long put delta after each 00:00 print.
Trade that many units for the short liability at the following 01:00 print,
including opening and flattening. Compare never hedging, every day and
rebalancing only if absolute delta error exceeds sqrt(2 × one-way cost rate)
in underlying units per option (heuristic, always close). No cross-trade netting.

Charge 10 bp fee and 2 bp half-spread per unit of hedge turnover including
exit. Segregate premium and short proceeds, no interest. Fund full strike
collateral at 5% annually to maturity and borrow short inventory at 3%
annually on start-of-day execution value, simple ACT/365. All are scenarios,
not reconstructed historical quotes. Report peak collateral and gross short
exposure, daily marked book drawdown from zero including open positions,
worst trades and dates. No margin calls, market impact, defaults or USDT/USD
conversion. Stress doubled fees, spread and financing at unchanged holdings.

Attribute against a frictionless six-hour delta benchmark. For each step
compute delta gain less option value change. Assign the whole step to a
jump proxy when absolute log return exceeds three model step SDs. Otherwise
show the local half-gamma times (model minus realised dollar variance) and
the exact remainder separately. Add actual less benchmark hedge gains
(interval, delay and skipped hedges), fees, spread, funding and markup.
Reconcile each trade. This split depends on grid and model, and cannot
identify physical jumps or continuous replication.

Before opening the holdout, check future perturbations, cash accounting and
fixed-seed no-cost GBM paths at zero markup. Require the frequent hedge mean
within four Monte Carlo standard errors of zero and strictly decreasing
dispersion from weekly to daily to six-hourly. Report every specification.
