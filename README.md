# Monte Carlo pricing of Asian options

How accurately can you price a put on the average of a stock’s prices? I compared six simulation methods with deterministic prices under Black-Scholes and Heston.

**With up to 65,536 evaluation paths, the smoothed split reached a price error of 0.0001 on four of six contracts. The textbook control reached it on none.** Error here is the root mean square error (RMSE) over 32 independent runs at each budget, on a stock worth 100.

| Target RMSE | Geometric control | Smoothed split | Smoothed split with Sobol’ points | Deterministic recursion |
|---|---:|---:|---:|---:|
| 0.001 | 2 of 6 | 6 of 6 | 6 of 6 | 6 of 6 |
| 0.0001 | 0 of 6 | 4 of 6 | 5 of 6 | 6 of 6 |

For the one-year Heston B put at the money, 1,024 smoothed paths gave an RMSE of 0.000081 in 9.3 ms. The control took 126 ms for 65,536 paths and gave 0.00113. These are median times on one desktop, including setup and the control’s 16,384-path pilot. [See the six contracts, times and implementation costs](results/frontier-v1/FINDINGS.md).

**Why there’s no speedup estimate at equal error.** In Heston C at the money, extrapolating the textbook times assumed that more paths would remove all error. At the projected 40.6 million paths, the price missed by 0.000806, or 9.4 standard errors. The monthly approximation introduces bias that survives averaging.

## Try it

From the checkout, in a Python 3.10+ virtual environment, run the example and rebuild the table of times from the recorded data.

```sh
python -m pip install '.[reference]'
python examples/asian_under_heston.py
mcpricing asian --strike 100 --error 0.0001
python benchmarks/frontier.py targets --output results/frontier-v1
```

The example prices one Heston put four ways. The command estimates the price and Greeks. `--error` targets the **sampling standard error of the price**. It cannot guarantee the error of an individual price or Greek.

[The target study](results/target-error-v1/FINDINGS.md) made 6,961 calls with a lower path cap than the CLI. It refused 580. Of 51 contract and target combinations, 49 met the RMSE target on returned prices, one missed and one returned no prices.

## How the split works

Let `A` be the arithmetic average of the stock prices, `G` their geometric average and `K` the strike. The textbook control uses the known price of the geometric put to correct the simulated price of the arithmetic put.

The split uses the fact that `A ≥ G`. When `G ≥ K` the put pays nothing. Otherwise,

```
max(K − A, 0) = (K − A) + max(A − K, 0).
```

The first term, restricted to `G < K`, has a known mean. The second contributes only when `G < K < A`. Simulating just that remainder reduces the variance. Integrating out one normal variable smooths it further.

For small volatility, a strike near the money and small carry, the predicted **per-path variance gains** over plain Monte Carlo scale as `R²` for the control, `R³` for the split and `R⁴` with smoothing. Here `R` is the standard deviation of `log G` divided by the expected variance of log prices across fixings. [The derivation](docs/SPLIT_ESTIMATOR.md) gives the assumptions and credits Curran and Dingeç, Sak and Hörmann for the underlying methods.

![Predicted variance gains as lines and simulations as points under Black-Scholes and two Heston models](results/gain-predictions-v1/law.svg)

[98 of 111 predictions](results/gain-predictions-v1/FINDINGS.md) were within a factor of 1.25 of the simulated gain. The formulas retain volatility-dependent terms. On [six at-the-money Black-Scholes cases with zero rates](results/scaling-law-v1/FINDINGS.md), all 18 predictions were within 10% without fitting. The limiting powers alone missed by up to 94%.

For [delta and gamma](results/split-greeks-v1/FINDINGS.md), the control’s gain falls to order `R` while the smoothed split keeps order `R⁴`. In Heston B at the money, delta variance fell by a factor of 42 with the control and about 859,000 with smoothing.

## Checks and limits

- **Rare events.** For Heston C at strike 80, nominal 95% intervals with smoothing covered the reference in only 73% of 1,000 trials at 256 paths. At strike 120 the unsmoothed split covered it in just 2%. [All 19 contracts](results/split-v1/FINDINGS.md).
- **References.** The [deterministic recursions](docs/REFERENCE_PRICES.md) make these comparisons possible. Refining one setting at a time moved the [Heston prices](results/heston-reference-v1/FINDINGS.md) by up to 3.2e−8. That measures sensitivity to settings. Agreement with a reference cannot certify its last digits. The [second derivation](results/verify-references-v1/FINDINGS.md) found errors that were fixed and cases the code now refuses.
- **Runtime.** The six-contract study used NumPy on one thread. A separate [C++17 benchmark](results/native-kernel-v3/FINDINGS.md) measured speedups of 3.45× to 14.96× over NumPy in 30 price and Greek workloads. Another 30 timings were extrapolated. The extension is optional.
- **Scope.** These are synthetic contracts with constant parameters. The models were never fitted to market prices. Ten-year coverage of the Greeks and a comparison at equal Greek accuracy remain open.

Run the tests against the checkout with `python -m unittest discover -s tests -v`. To include the native tests locally, install with `python -m pip install -e '.[reference]'` and a C++17 compiler. CI also tests the wheel without a compiler.

## Other studies

[Basket options](results/baskets-v1/FINDINGS.md) · [Sobol’ paths](results/rqmc-v1/FINDINGS.md) · [Sobol’ with smoothing](results/rqmc-smooth-v1/FINDINGS.md) · [Multilevel Monte Carlo](results/heston-mlmc-v1/FINDINGS.md) · [Barrier Greeks](results/barrier-greeks-v1/FINDINGS.md) · [European puts](docs/EUROPEAN.md) · [Portfolio workbench](docs/WORKBENCH.md)

This rebuild of a student project was written with AI assistance. [Experiment notes](docs/PROVENANCE.md) · [Contributing](CONTRIBUTING.md)
