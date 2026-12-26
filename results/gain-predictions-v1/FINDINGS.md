# Predicting the gains before simulating a price

A short formula predicts how much each method gains, and the simulations agree with it over ten orders of magnitude. 98 of 111 predicted gains lie within a factor of 1.25 of the simulated ones. The simulated gains run from 9.6 to 360,000,000,000. Nothing was fitted.

![Predicted gains as lines and simulated gains as points, for Black-Scholes and two Heston models](law.svg)

A gain is the variance of one plain path divided by the variance of one path of the method. [The derivation](../../docs/SPLIT_ESTIMATOR.md), section 4, gives its leading term. Under Black-Scholes that is a closed formula. Under Heston it is averaged over simulated paths of the variance, and no price is simulated. The simulated gains were recorded earlier, in [scaling-law-v1](../scaling-law-v1/FINDINGS.md) and [split-v1](../split-v1/FINDINGS.md). The predictions use other random numbers.

## The one-year Heston contracts

Predicted / simulated. The strike is `K`, and [heston-reference-v1](../heston-reference-v1/FINDINGS.md) defines the cases.

| Case | K | Control | Split | Smoothed split |
|---|---:|---:|---:|---:|
| A, mild | 80 | 83 / 101 | 1,040 / 1,000 | 20,200 / 20,000 |
| | 100 | 766 / 804 | 92,400 / 94,900 | 4,080,000 / 4,330,000 |
| | 120 | 1,340 / 1,380 | 198,000 / 208,000 | 40,500,000 / 40,500,000 |
| B, equity-like | 80 | 52 / 67 | 635 / 625 | 9,990 / 10,600 |
| | 100 | 421 / 459 | 99,600 / 104,000 | 4,840,000 / 4,820,000 |
| | 120 | 554 / 582 | 157,000 / 153,000 | 51,300,000 / 47,800,000 |
| C, hard | 80 | 70 / 89 | 2,740 / 3,050 | 14,900 / 20,100 |
| | 100 | 240 / 263 | 164,000 / 171,000 | 10,500,000 / 11,800,000 |
| | 120 | 268 / 293 | 1,100,000 / 1,330,000 | 1,410,000,000 / 1,350,000,000 |

[table.md](table.md) has all 37 problems with their standard errors. [contracts.svg](contracts.svg) shows the 19 contracts in one picture.

## Where the prediction is poor

- **Ten years (case D).** Six of its 15 predictions are off by more than a factor of 1.25. The worst is the control at strike 60, with 5.7 predicted and 9.6 simulated. The formula is the first term for small variance, and over ten years the variance is not small.
- **The control far out of the money.** At strike 80 the simulated gain is 1.2 to 1.3 times the predicted one in all three cases above. In case C the smoothed split is off by as much.
- **Tiny variance, unsmoothed split.** Four predictions differ by more than 1.25, but here the simulation is the uncertain side. Few of its paths have a remainder at all, and its standard errors reach 124%.

The errors are mostly on one side. For the control the median of predicted over simulated is 0.92, so the formula is slightly pessimistic. For the split and the smoothed split it is 0.99 and 1.00.

## How it was run

    python benchmarks/gain_predictions.py run --output results/gain-predictions-v1
    python benchmarks/gain_predictions.py report --output results/gain-predictions-v1

The grid was fixed in the script before the run and every case is recorded. Heston predictions average over 2^19 variance paths, in case D over 2^15 because it has 120 fixings. Their standard errors are at most 9%. The run used commit 191f8e8 on an Intel Core i9-10900K with Python 3.14.6 and NumPy 2.5.4. It took no timings: it was paused whenever another benchmark needed the machine.
