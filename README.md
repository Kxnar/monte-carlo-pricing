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

On a [grid of 48 Black-Scholes puts](results/contract-grid-v1/FINDINGS.md), the smoothed split with ordinary Monte Carlo was **faster on 26 contracts**, slower on 15 and missed the 0.005 root mean square error (RMSE) target on seven. For each put we used the fastest fitted geometric control that met the target, allowing ordinary Monte Carlo or scrambled Sobol sampling. Across the 41 passing pairs, the median ratio of control time to split time was **2.57**. The split lost on short contracts where 16 paths were enough and on two-year contracts at 80% volatility. In the worst case it took 7.6 times as long as the scrambled Sobol control. With Sobol sampling on both sides, the split was slower in 26 of 36 passing comparisons. At a tighter target of 0.0001 on eight puts with 20% volatility, seven pairs passed. The split was faster on six of them, with a median ratio of 7.27 against the fastest passing control.

The [earlier 1.55 s versus 1.6 ms example](results/frontier-v1/FINDINGS.md) used fixed budgets on one monthly put at a tighter target of 0.0001. In the new study, 32 pilot trials selected 512 split paths for that put. Its RMSE rose to 0.000111 on 64 fresh trials, so there is no matched time ratio for that pair. The grid reports fitting and budget search costs separately.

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
