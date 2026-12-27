# Monte Carlo pricing of Asian options

How much of an Asian put’s price do you need to simulate?

An Asian put pays the difference if the average stock price falls below an agreed price called the strike.

[Try it in your browser](https://kxnar.github.io/monte-carlo-pricing/demo/) ·
[When a hedge changes sign](https://kxnar.github.io/monte-carlo-pricing/demo/barrier/) ·
[Fit Bitcoin option quotes](https://kxnar.github.io/monte-carlo-pricing/demo/surface/)

Or open [`demo/index.html`](demo/index.html) locally. It works offline.

Compare plain Monte Carlo, the geometric control and the split on the same paths.
The split prices part of the payout exactly and simulates the correction.
In the Black–Scholes run below, **50 of 8,192 paths needed a correction**.

![The plain estimate moves around the reference price of 4.88878. The split stays close from the start.](demo/paths.png)

[Compare three volatility surfaces](https://kxnar.github.io/monte-carlo-pricing/demo/surface/) fitted to ten days of Bitcoin option quotes from Binance Vision.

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

[Methods and results](docs/SPLIT_ESTIMATOR.md#reading-the-demo) · [Earlier European put study](results/reconstruction-v3/REPORT.md) · [Reproduce the studies](results/REPRODUCE.md) · [Barrier option Greeks](results/barrier-sign-v1/FINDINGS.md) · [Reference prices](docs/REFERENCE_PRICES.md) · [Contributing](CONTRIBUTING.md)

The models are synthetic. This rebuild of a student project was written with AI assistance.
