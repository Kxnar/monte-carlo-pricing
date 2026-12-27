# Monte Carlo pricing of Asian options

**I predicted the variance reduction of three Asian put estimators to within 10% across six at-the-money Black-Scholes volatility settings.** The largest difference from simulation was 9.26% across 18 comparisons, with no fitted parameters. The [experiment](results/scaling-law-v1/FINDINGS.md) used twelve monthly fixings, a one-year maturity, zero rates and volatilities from 5% to 80%.

For small volatility, the geometric control, split and smoothed split reduce variance per path by factors of order `h⁻²`, `h⁻³` and `h⁻⁴`, where `h = σ√T`. This assumes fixed relative fixing dates and that log moneyness and carry shrink at least as fast as `h`. The predictions retain volatility-dependent terms. Using the limiting constants alone missed by up to 94%.

An Asian put pays when the arithmetic average of the stock prices falls below the strike. The textbook control uses the known price of the geometric put. The split uses the fact that the arithmetic average is always at least as large as the geometric average. Only a small remainder needs simulation, and integrating out one normal variable smooths it further. [Derivation and assumptions](docs/SPLIT_ESTIMATOR.md)

![Variance gains under Black-Scholes and two Heston models](results/scaling-law-v1/law.png)

## Where error estimates fail

[Heston case C](results/heston-reference-v1/FINDINGS.md) has a spot price of 100, monthly fixings and a highly variable variance process.

- **Time steps.** In case C at the money, the textbook control’s monthly time-step bias had a root mean square of **0.000759**, about **7.6 times** the 0.0001 target. Adding paths cannot reach that target with these monthly steps and pilot slopes. A [40.6-million-path check](results/frontier-v1/FINDINGS.md) missed by 9.4 sampling standard errors.
- **Rare events.** At strike 80 in case C, nominal 95% intervals for the smoothed split covered the reference in **75.4%** of 2,048 independent trials with 256 paths. With 4,096 paths, coverage rose to 91.6%. [Interval checks](results/split-v1/FINDINGS.md)

[Checking the conditional integral](results/numerical-error-v1/FINDINGS.md) shows why a small sampling error can coexist with a price error of 0.164.

## Accuracy and time

On [24 new Black-Scholes puts](results/contract-grid-v2/FINDINGS.md), a rule fixed before testing **missed the 0.005 root mean square price error target on three**. It used the smoothed split with ordinary Monte Carlo when `σ√T < 0.8` and with rotated Sobol points otherwise. The rule and both fitted geometric controls met the target on 15 puts. The rule was faster on all 15. The rotated split alone passed all 24, but I kept the original rule for scoring.

The ordinary Monte Carlo control missed on six puts and the scrambled Sobol control on one. Across the 20 puts where the rule and Sobol control passed, the median ratio of control time to split time was **3.61**. These timings cover repeat pricing. The study reports setup, fitting and budget selection costs separately.

## Try it

From a checkout in a Python 3.10+ virtual environment, install the package and print the recorded variance gains.

```sh
python -m pip install '.[reference]'
python benchmarks/split_study.py table --output results/scaling-law-v1
```

Price a put four ways, then try a sampling standard error target for the price. The target cannot guarantee the accuracy of a single estimate or its Greeks.

```sh
python examples/asian_under_heston.py
mcpricing asian --strike 100 --error 0.0001
```

Check the Heston bias and coverage, then run the tests against the installed package. The C++17 extension is optional.

```sh
python benchmarks/heston_diagnostics.py
python -I -m unittest discover -s tests -v
```

[Earlier European put study](results/reconstruction-v3/REPORT.md) · [Reproduce the studies](results/REPRODUCE.md) · [Reference prices](docs/REFERENCE_PRICES.md) · [Contributing](CONTRIBUTING.md)

The models are synthetic. This rebuild of a student project was written with AI assistance.
