# Monte Carlo pricing of Asian options

**I predicted the variance reduction of three Asian put estimators to within 10% across six at-the-money Black-Scholes volatility settings.** The largest difference from simulation was 9.26% across 18 comparisons, with no fitted parameters. The [experiment](results/scaling-law-v1/FINDINGS.md) used twelve monthly fixings, a one-year maturity, zero rates and volatilities from 5% to 80%.

For small volatility, the geometric control, split and smoothed split reduce variance per path by factors of order `h⁻²`, `h⁻³` and `h⁻⁴`, where `h = σ√T`. This assumes fixed relative fixing dates and that log moneyness and carry shrink at least as fast as `h`. The predictions retain volatility-dependent terms. Using the limiting constants alone missed by up to 94%.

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

These are fixed budgets. A [paired benchmark](benchmarks/matched_accuracy.py) uses fresh seeds and reports a speed comparison only if both methods reach the target. The final timing run awaits a quiet machine. [Earlier measurements at targets both methods reached](results/frontier-v1/FINDINGS.md)

## Try it

From the checkout in a Python 3.10+ virtual environment, run the example, rebuild the timing table and verify the Heston findings.

```sh
python -m pip install '.[reference]'
python examples/asian_under_heston.py
mcpricing asian --strike 100 --error 0.0001
python benchmarks/frontier.py targets --output results/frontier-v1
python benchmarks/heston_diagnostics.py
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

The same variance gains can be written as `R²` for the control, `R³` for the split and `R⁴` with smoothing. Here `R` is the standard deviation of `log G` divided by the expected variance of log prices across fixings. [The derivation](docs/SPLIT_ESTIMATOR.md) gives the assumptions and credits Curran and Dingeç, Sak and Hörmann for the underlying methods.

![Predicted variance gains as lines and simulations as points under Black-Scholes and two Heston models](results/gain-predictions-v1/law.svg)

[98 of 111 predictions](results/gain-predictions-v1/FINDINGS.md) were within a factor of 1.25 of the simulated gain. The wider grid includes Heston models and strikes away from the money, where the 10% result does not generally hold.

For [delta and gamma](results/split-greeks-v1/FINDINGS.md), the control’s gain falls to order `R` while the smoothed split keeps order `R⁴`. In Heston B at the money, delta variance fell by a factor of 42 with the control and about 859,000 with smoothing.

## Checks and limits

- **References.** The [deterministic recursions](docs/REFERENCE_PRICES.md) make these comparisons possible. Refining one setting at a time moved the [Heston prices](results/heston-reference-v1/FINDINGS.md) by up to 3.2e−8. That measures sensitivity to settings. Agreement with a reference cannot certify its last digits. The [second derivation](results/verify-references-v1/FINDINGS.md) found errors that were fixed and cases the code now refuses.
- **Runtime.** The six-contract study used NumPy on one thread. The optional [C++17 kernels](results/native-kernel-v3/FINDINGS.md) were tested separately at fixed path counts. The report distinguishes direct timings from projections.
- **Scope.** These are synthetic contracts with constant parameters. The models were never fitted to market prices. Ten-year coverage of the Greeks and a comparison at equal Greek accuracy remain open.

Run the tests against the checkout with `python -m unittest discover -s tests -v`. To include the native tests locally, install with `python -m pip install -e '.[reference]'` and a C++17 compiler. CI also tests the wheel without a compiler.

## Other studies

[Basket options](results/baskets-v1/FINDINGS.md) · [Sobol’ paths](results/rqmc-v1/FINDINGS.md) · [Sobol’ with smoothing](results/rqmc-smooth-v1/FINDINGS.md) · [Multilevel Monte Carlo](results/heston-mlmc-v1/FINDINGS.md) · [Barrier Greeks](results/barrier-greeks-v1/FINDINGS.md) · [European puts](docs/EUROPEAN.md) · [Portfolio workbench](docs/WORKBENCH.md)

This rebuild of a student project was written with AI assistance. [Experiment notes](docs/PROVENANCE.md) · [Contributing](CONTRIBUTING.md)
