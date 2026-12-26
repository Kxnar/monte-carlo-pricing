# Monte Carlo pricing of Asian options

**I predicted the variance reduction of three Asian put estimators to within 10% across six at-the-money Black-Scholes volatility settings.** The largest difference from simulation was 9.26% across 18 comparisons, with no fitted parameters. The [experiment](results/scaling-law-v1/FINDINGS.md) used twelve monthly fixings, a one-year maturity, zero rates and volatilities from 5% to 80%.

For small volatility, the geometric control, split and smoothed split reduce variance per path by factors of order `h⁻²`, `h⁻³` and `h⁻⁴`, where `h = σ√T`. This assumes fixed relative fixing dates and that log moneyness and carry shrink at least as fast as `h`. The predictions retain volatility-dependent terms. Using the limiting constants alone missed by up to 94%.

An Asian put pays when the arithmetic average of the stock prices falls below the strike. The textbook control uses the known price of the geometric put. The split uses the fact that the arithmetic average is always at least as large as the geometric average. Only a small remainder needs simulation, and integrating out one normal variable smooths it further. [Derivation and assumptions](docs/SPLIT_ESTIMATOR.md)

![Variance gains under Black-Scholes and two Heston models](results/scaling-law-v1/law.png)

## Where error estimates fail

[Heston case C](results/heston-reference-v1/FINDINGS.md) has a spot price of 100, monthly fixings and a highly variable variance process.

- **Time steps.** In case C at the money, the textbook control’s monthly time-step bias had a root mean square of **0.000759**, about **7.6 times** the 0.0001 target. Adding paths cannot reach that target with these monthly steps and pilot slopes. A [40.6-million-path check](results/frontier-v1/FINDINGS.md) missed by 9.4 sampling standard errors.
- **Rare events.** At strike 80 in case C, nominal 95% intervals for the smoothed split covered the reference in **75.4%** of 2,048 independent trials with 256 paths. With 4,096 paths, coverage rose to 91.6%. [Interval checks](results/split-v1/FINDINGS.md)

## Accuracy and time

For a 12-fixing Black-Scholes put, both methods reached a root mean square price error (RMSE) below 0.0001 in [32 held-out trials](results/frontier-v1/held-out-prices.csv). Errors are measured against a deterministic price, so they include any bias.

| Method | Evaluation paths | Observed RMSE |
|---|---:|---:|
| Geometric control | 4,000,000 | 0.0000778 |
| Smoothed split | 1,024 | 0.0000858 |

A [paired benchmark](benchmarks/matched_accuracy.py) repeated both budgets with 32 fresh seeds on a quiet Ryzen 7 5700U, using NumPy on one thread. Both methods met the target again, with RMSEs of 0.0000912 and 0.0000762. **The geometric control took 1.55 s and the smoothed split 1.6 ms, a median paired ratio of about 950.** That ratio is for this one contract at these path counts. Neither count is the minimum needed, and the ratio does not carry over to other contracts. [Raw pairs](results/frontier-v1/matched-accuracy.json) · [Earlier measurements at targets both methods reached](results/frontier-v1/FINDINGS.md)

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

[Reproduce the studies](results/REPRODUCE.md) · [Reference prices](docs/REFERENCE_PRICES.md) · [Contributing](CONTRIBUTING.md)

The models are synthetic. This rebuild of a student project was written with AI assistance.
