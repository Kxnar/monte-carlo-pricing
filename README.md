# Monte Carlo pricing of Asian options

Plain Monte Carlo, a geometric control variate and a split estimator for arithmetic Asian puts.

[Asian put pricing](https://kxnar.github.io/monte-carlo-pricing/demo/) ·
[Barrier delta](https://kxnar.github.io/monte-carlo-pricing/demo/barrier/) ·
[Barrier gamma](https://kxnar.github.io/monte-carlo-pricing/demo/barrier/gamma.html) ·
[BTC implied volatility](https://kxnar.github.io/monte-carlo-pricing/demo/surface/)

Open [`demo/index.html`](demo/index.html) to run the demos offline.

![The plain estimate moves around the reference price of 4.88878. The split stays close from the start.](demo/paths.png)

SVI, Heston and Bates fits to ten days of BTC/USDT options from Binance Vision.

[![Fitted Bitcoin volatility surface and smile, derived from Binance Vision under CC BY-NC-SA 4.0](demo/surface/preview-v2.png)](https://kxnar.github.io/monte-carlo-pricing/demo/surface/)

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

[Methods and results](docs/SPLIT_ESTIMATOR.md#reading-the-demo) · [Earlier European put study](results/reconstruction-v3/REPORT.md) · [Reproduce the studies](results/REPRODUCE.md) · [Barrier delta](results/barrier-sign-v1/FINDINGS.md) · [Barrier gamma](results/first-shock-v1/FINDINGS.md) · [Gamma at equal cost](results/cycle-gamma-v1/FINDINGS.md) · [Daily gamma validation](results/daily-gamma-v1/FINDINGS.md) · [Reference prices](docs/REFERENCE_PRICES.md) · [Contributing](CONTRIBUTING.md)

The models are synthetic. This rebuild of a student project was written with AI assistance.
