# Monte Carlo option pricing

How long does it take to price an Asian option to a given error, and when does the textbook way of reducing the noise stop being enough?

An Asian option pays on the average price over a set of dates. That average has no simple distribution, so the option is usually priced by simulation. The textbook improvement is a control variate. The option on the *geometric* average has a known price, so you simulate both and correct one by the error of the other.

## What I found

**One ratio decides how much each method gains.** The control removes the noise that the two averages share. What it leaves is the gap between them, which it cannot see. Let `R` be the shared noise divided by the gap. The control then cuts the variance by a factor of order `R²`. The same information can be used better. Split the payoff into a part whose mean is known exactly and a small remainder, and simulate only the remainder: that gains `R³`. Averaging the remainder over one direction by quadrature gains `R⁴`.

For an Asian option `R` is proportional to 1/(σ√T), so the control fades as volatility and maturity grow.

![Gains of the three estimators against total variance under Black-Scholes and two Heston models](results/gain-predictions-v1/law.svg)

The points are simulations. The lines are predictions with nothing fitted, also in the two panels where the variance is random (the Heston model). Of 111 predictions, 98 are within a factor of 1.25 of the simulated gain, over gains from 9.6 to 360 billion. [The derivation](docs/SPLIT_ESTIMATOR.md) is short and says when the powers fail. [The predictions](results/gain-predictions-v1/FINDINGS.md) and [the simulations](results/scaling-law-v1/FINDINGS.md) are recorded separately.

**Delta and gamma are where the textbook method is weakest.** Differentiating the payoff leaves a jump at the strike, and the control has its jump in a slightly different place. Its gain drops from order `R²` to `R`. The smoothed split keeps `R⁴`. For Heston B at the money, the control cuts the variance of delta 42 times and the smoothed split 859,000 times.

![Gains for price, delta, gamma and vega against R](results/split-greeks-v1/gains.svg)

[Gains, checks and failures for the Greeks](results/split-greeks-v1/FINDINGS.md).

**The size of the gain for the price.** This table counts how many times less variance each method has per path than plain Monte Carlo:

| Contract | Textbook control | Split | Split, smoothed |
|---|---:|---:|---:|
| Black-Scholes, one year, at the money | 1,514 | 90,000 | 6,220,000 |
| Heston B, one year, at the money | 459 | 104,000 | 4,800,000 |
| Heston B, strike 80 | 67 | 620 | 10,600 |
| Heston C (violent variance), strike 80 | 89 | 3,000 | 20,100 |
| Heston D, ten years, at the money | 53 | 960 | 5,700 |

[All 19 contracts with standard errors](results/split-v1/FINDINGS.md).

**The gain in time.** A smoothed path takes longer than a plain one, and the known part has to be computed first. This table includes everything. It gives the seconds to an error of 0.0001, on one thread:

| Contract | Price | Plain | Textbook control | Split, smoothed | Deterministic |
|---|---:|---:|---:|---:|---:|
| Black-Scholes, 12 dates, at the money | 4.04 | (782) | (0.47) | 0.0015 | 0.0016 |
| Black-Scholes, 52 dates, high volatility | 16.31 | (over 1 h) | (263) | (4.3) | 0.014 |
| Heston B, at the money | 3.37 | (over 1 h) | (15) | 0.0093 | 0.88 |
| Heston B, strike 80 | 0.22 | (367) | (6) | 0.08 | 0.9 |
| Heston C, at the money | 3.28 | (over 1 h) | (54) | 0.011 | 4.6 |
| Heston C, strike 80 | 0.79 | (2,372) | (24) | (0.21) | 4.3 |

Brackets are extrapolated from runs of up to 65,536 paths. So the textbook control is enough for an error of about 0.001, which it reaches within 0.6 seconds in five of these six contracts. For smaller errors the smoothed split is 60 to 5,000 times faster. [All errors and methods, with a figure](results/frontier-v1/FINDINGS.md).

None of the building blocks is new. The split is due to Curran (1994), and Dingeç, Sak and Hörmann (2015) combine a control variate with this kind of smoothing for Heston and other models. What I did is derive the scaling and its constants, implement the method and the references it is judged by, and measure where each one wins.

## How the split works

The arithmetic average `A` is never below the geometric average `G`. A put with strike `K` therefore pays nothing when `G` is above `K`, and

```
max(K - A, 0)  =  (K - A) where G < K    +    max(A - K, 0) where G < K
                  mean known exactly          simulated
```

The first mean is a few normal probabilities under Black-Scholes and one Fourier integral under Heston. The second term is nonzero only when `K` falls between the two averages, which are close together.

## How the prices were checked

- **Black-Scholes.** A backward recursion on a grid. It agrees with published tables to their last digit and with itself to 13 digits.
- **Heston.** A recursion over the average and the variance, stable to between 3e-8 and 3e-12 when each numerical setting is refined. An independent simulation agrees in 42 comparisons.
- **A second derivation.** Every reference formula was derived again without reading the code, and then compared. That found four errors in the references, now fixed, and limits that are still open: [references](results/verify-references-v1/FINDINGS.md), [Greeks](results/verify-greeks-v1/FINDINGS.md).
- **QuantLib.** European and geometric Asian prices agree. Two things did not match at first. One of QuantLib's integrals stops too early by default in a hard case, which is worth 0.016 on a price of 3.50. And three of the five ten-year prices quoted in its tests differ from mine by more than simulation noise allows. I have not seen the paper they come from, so I cannot say why.

[Derivations](docs/REFERENCE_PRICES.md) | [Recorded reference prices](results/heston-reference-v1/FINDINGS.md)

## Where it does not work

- Under Black-Scholes, simulation is not needed at all. A deterministic recursion prices the 12-date contract in 1.6 ms with an error of 3e-10.
- The Heston model has a deterministic price here too. It takes 0.9 to 4.6 seconds and has more settings to get wrong, but below an error of about 0.00001 it is the fastest method. Every simulation error here is measured against it.
- Without the smoothing, the split's error bar cannot be trusted in small samples. In the worst contract only one path in 9,500 reaches the remainder, and a 95% interval from 256 paths holds 2% of the time. [Smoothing repairs most of this](results/split-v1/FINDINGS.md), but far out of the money with a violent variance a 256-path interval still holds only 73% of the time.

## Try it

You need Python 3.10 or later and NumPy. SciPy computes the deterministic Heston price, and QuantLib is used for some checks.

```sh
python -m pip install '.[reference]'
python examples/asian_under_heston.py
```

This prices one option four ways and prints each price, its standard error and its time.

To get the price and Greeks to an error of your choice:

```sh
mcpricing asian --strike 100 --error 0.0001
```

It picks the method, runs a pilot to find the number of paths, and prices from fresh ones. [In 6,961 recorded calls](results/target-error-v1/FINDINGS.md) the error was at or below the request in 49 of the 50 cells that gave an answer. The exception is the contract whose variance is carried by rare paths.

If a C++ compiler is present, `pip` also builds a compiled version of the inner loops. It gives the same numbers up to rounding and makes whole prices 2 to 15 times faster ([measurements](results/native-kernel-v3/FINDINGS.md)). The timings above are from NumPy alone.

## The other studies

| Question | Short answer |
|---|---|
| [Does the same ratio decide for baskets?](results/baskets-v1/FINDINGS.md) | Yes, with the same powers 2, 3 and 4, for baskets and for Asian options on baskets. For 30 equal assets with correlation 0.3, the smoothed split reaches an error of 0.001 in 0.004 seconds, the textbook control in 0.19. The law fails when the assets have very different prices or volatilities, or when the common variance is large. |
| [What do Sobol' points add?](results/rqmc-v1/FINDINGS.md) | With the right path construction, 10.5 to 151 times less error than plain Monte Carlo at 1,024 points. Once both use the textbook control, 2.8 to 7.4 times. |
| [And on top of the smoothed split?](results/rqmc-smooth-v1/FINDINGS.md) | Under Black-Scholes, another 35 to 93 times less error at 4,096 paths. Under Heston only 1.7 to 14 times, and where rare paths carry the variance the error bars are too narrow. |
| [Is multilevel Monte Carlo still worth it under Heston?](results/heston-mlmc-v1/FINDINGS.md) | Not for the one-year contracts, down to an error of 0.001. Good controls remove the time-stepping error as well as the noise, so there is nothing left for more levels to do. In the hardest case, three controls save a factor of 77,000 and multilevel without them a factor of 7. |
| [Why is the simple delta of a barrier option wrong?](results/barrier-greeks-v1/FINDINGS.md) | Differentiating the payoff ignores the jump at the barrier. For one monthly-monitored put it converges to −0.145 where the delta is +0.060, however many paths are used. Simulating only the paths that survive fixes this. Against the standard unbiased method it gains a median factor of 1.5 per CPU second for delta and 6.2 for vega. |
| [When does importance sampling pay for its tuning?](docs/EUROPEAN.md) | It cut the variance of a European put about 9.5 times, but a single price does not repay the search. |

Each results folder holds the raw records, seeds, command and machine. The grids were fixed before the runs, and failures are kept.

The [Asian portfolio workbench](docs/WORKBENCH.md) is a separate command-line tool. It prices a small book of Asian options with delta and vega, checks it against QuantLib and writes a report.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests compare the code with closed forms, published tables, SciPy, QuantLib and brute-force integration. Those that need SciPy or QuantLib are skipped without them. GitHub Actions runs them on Linux, Windows and macOS.

## Limits

The models are synthetic, with constant parameters, and nothing is fitted to market data. Timings come from one desktop computer and one thread while other programs were running.

This began as a rebuild of a student project whose original code was lost, and it was written with AI assistance. The [experiment notes](docs/PROVENANCE.md) record what changed, and [CONTRIBUTING.md](CONTRIBUTING.md) explains how to add an experiment.
