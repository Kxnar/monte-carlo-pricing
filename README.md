# Monte Carlo pricing of Asian options

How much of an Asian put’s price do you need to simulate?

An Asian put pays the difference if the average stock price falls below an agreed price called the strike.

[Try it in your browser](https://kxnar.github.io/monte-carlo-pricing/demo/) or open
[`demo/index.html`](demo/index.html) locally. It works offline.

Plain Monte Carlo simulates stock prices, works out what the option pays on each path and
averages the payouts. The answer moves around each time you draw new paths.

There’s a second way to average the prices. Multiply them and take the corresponding root.
This geometric average can never exceed the ordinary average. That lets us split the payout
into a part we can price exactly and a correction. **Only 50 of the 8,192 paths below
needed a correction.** On those paths the strike fell between the two averages.

![The plain estimate moves around the reference price of 4.88878. The split stays close from the start.](demo/paths.png)

The stock starts at 100 and the strike is 100. The option runs for a year with twelve monthly
observations, 20% volatility and no interest or dividends. The dashed line on the right uses the textbook
method, which corrects the estimate using the known price of a put on the geometric average.
The picture shows one run under Black–Scholes, with seed 2026. Try raising the volatility
and extending the contract to see the gap between the averages grow.

## What if volatility comes from the market?

I [fitted Heston to Bitcoin options](https://kxnar.github.io/monte-carlo-pricing/demo/surface/) on two days in August 2023. It beat flat volatility on withheld strikes both days. On the more volatile day, a simple quadratic smile beat Heston by a factor of three on error. [How I checked the fit](results/btc-surface-v1/FINDINGS.md)

[![Bitcoin volatility surface and Asian prices derived from Binance Vision, CC BY-NC-SA 4.0](demo/surface/preview.png)](https://kxnar.github.io/monte-carlo-pricing/demo/surface/)

## Run the Python experiments

From a checkout in a Python 3.10+ virtual environment, install the package and price a put
four ways. The C++17 extension is optional.

```sh
python -m pip install '.[reference]'
python examples/asian_under_heston.py
```

Print the recorded variance reductions and try a sampling error target. The target cannot
guarantee the accuracy of a single price or its sensitivities to changes in the inputs.

```sh
python benchmarks/split_study.py table --output results/scaling-law-v1
mcpricing asian --strike 100 --error 0.0001
```

Run the Heston checks and package tests. The last command compares the browser code with
the installed package on the same random draws and needs Node.js.

```sh
python benchmarks/heston_diagnostics.py
python -I -m unittest discover -s tests -v
python -I demo/test_pricing.py
```

## Where did it miss?

**The pricing rule missed the error target on 3 of 24 new contracts.** The number of paths
looked sufficient in the pilot runs. On fresh draws the root mean square price error
exceeded 0.005 on all three. Both textbook methods passed on those contracts.
[All 24 results](results/contract-grid-v2/FINDINGS.md)

**The 95% intervals contained the reference price only 75.4% of the time** in one test.
A simulation can see so few large corrections that it reports a narrow interval.
This happened with a version of the split that averages over one of the random inputs
(the smoothed split) at strike 80 in [Heston case C](results/heston-reference-v1/FINDINGS.md),
where volatility itself varies sharply. The test used 2,048 trials with 256 paths each.
With 4,096 paths, coverage rose to 91.6%. [Interval checks](results/split-v1/FINDINGS.md)

**More paths cannot fix a time step that’s too large.** In the same model, with spot
and strike both 100, the textbook control used monthly steps. The root mean square bias
across pilot fits was 0.000759, about 7.6 times the target of 0.0001.
A [40.6-million-path check](results/frontier-v1/FINDINGS.md) missed by 9.4 sampling standard errors.

**A small sampling error can hide an inaccurate integral.** On one eight-year put,
using six integration points would have overpriced it by 0.164. The package flagged
that contract, but missed six others with large errors on individual paths and small
errors on average. [Checking the conditional integral](results/numerical-error-v1/FINDINGS.md)

## How much noise can we remove?

Variance measures how much the simulated payouts vary from path to path. At 20% volatility
in the [Black–Scholes experiment](results/scaling-law-v1/FINDINGS.md), the split reduced
variance by a factor of about 105,000. The textbook control reduced it by 1,469. These compare
one path at a time and exclude the cost of computing it.

I predicted the variance reduction for the textbook control, split and smoothed split
without fitting any parameters. Across six volatilities from 5% to 80%, **all 18 predictions were within 10% of simulation**.
The largest difference was 9.26% in the recorded study and 9.27% with the current
integration rule. The contracts had the same strike, spot and schedule as the demo’s
starting contract.

For small volatility, write `h = σ√T`. The gains for the geometric control, split and
smoothed split grow in proportion to `h⁻²`, `h⁻³` and `h⁻⁴`. This requires fixed relative
observation dates, with log moneyness and carry shrinking at least as fast as `h`.
The predictions retain terms that depend on volatility. Using the limiting constants
alone missed by up to 94%. [Derivation and assumptions](docs/SPLIT_ESTIMATOR.md)

![Variance gains under Black-Scholes and two Heston models](results/scaling-law-v1/law.png)

## What did it cost at the same accuracy?

The [rule fixed before testing](results/contract-grid-v2/PLAN.md) used the smoothed split
with ordinary Monte Carlo when `σ√T < 0.8` and with rotated Sobol points otherwise.
The rotated split alone passed all 24 contracts. I kept the original rule for scoring.

The fitted geometric controls missed on six contracts with ordinary Monte Carlo and one
with scrambled Sobol points. All three methods passed on 15 contracts. The rule was
faster on all 15. Across the 20 where the rule and Sobol control passed, the median
ratio of control time to split time was 3.61. These timings cover repeat pricing.
The study reports setup, fitting and budget selection costs separately.
[Timing tables](results/contract-grid-v2/FINDINGS.md) · [Quiet repeat](results/contract-grid-v2-quiet/FINDINGS.md)

[Earlier European put study](results/reconstruction-v3/REPORT.md) · [Reproduce the studies](results/REPRODUCE.md) · [Reference prices](docs/REFERENCE_PRICES.md) · [Contributing](CONTRIBUTING.md)

The original simulation studies use synthetic parameters. This rebuild of a student project was written with AI assistance.
