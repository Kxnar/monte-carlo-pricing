# The compiled kernel, second pass

## One pass over the fixings instead of ten

The best estimator here simulates a small remainder. For every path, NumPy evaluates the average A(x) of exponentials over all fixings about ten times: three or four Newton steps to find where A meets the strike, then six quadrature nodes. All these points lie close together. The kernel therefore makes one pass, which gives a Taylor polynomial of degree 10, and does the rest on that polynomial. Where the interval is too long for the polynomial, it uses NumPy's method.

To separate this idea from the gain of compiling, NumPy's method was compiled too (CPU time ratios):

| Input | compiling | one pass | together |
|---|---:|---:|---:|
| Black-Scholes, 12 fixings | 4.6 | 2.6 | 12.1 |
| Black-Scholes, 52 fixings | 8.7 | 3.1 | 27.3 |
| Heston, 12 fixings | 4.3 | 2.4 | 10.7 |
| Heston, 120 fixings | 8.7 | 2.9 | 25.0 |

## Before and after

CPU nanoseconds per path and fixing on one thread, medians [quartiles]. The estimators use 1,048,576 paths and 15 repeats, the remainder 4,096 paths and 61 repeats. "Before" is pass 1 for the estimators and NumPy for the remainder.

| | Fixings | Before | After | Ratio |
|---|---:|---:|---:|---:|
| Plain | 12 | 5.70 [5.44, 5.84] | 2.82 [2.76, 3.01] | 2.02 |
| Antithetic | 12 | 2.88 [2.83, 2.94] | 1.64 [1.60, 1.69] | 1.75 |
| Geometric control | 12 | 5.73 [5.61, 6.56] | 3.11 [3.05, 3.27] | 1.84 |
| Plain | 52 | 5.24 [5.20, 5.44] | 2.74 [2.64, 2.81] | 1.91 |
| Antithetic | 52 | 2.82 [2.77, 2.88] | 1.53 [1.49, 1.54] | 1.84 |
| Geometric control | 52 | 5.47 [5.38, 5.61] | 2.79 [2.75, 2.91] | 1.96 |
| Remainder, Black-Scholes | 12 | 114.70 [112.60, 118.91] | 9.44 [9.11, 9.91] | 12.1 |
| Remainder, Black-Scholes | 52 | 178.33 [172.90, 185.59] | 6.53 [6.31, 6.79] | 27.3 |

**Every ratio on this page compares medians from one interleaved run**, in random order within each repeat. The nanoseconds were measured on a busy PC and should not be compared with other runs. Other programs used 44% of the processor just before the run, and 7% to 76% before single cells.

[table.md](table.md) has every cell. Against price-only NumPy the estimators are 5.4 to 7.1 times faster at this size. Six threads give 5.05 times the speed of one (wall clock).

## Accuracy

- Against deterministic prices of six contracts, 88 z-scores have mean 0.09 and mean square 0.88; four exceed 1.96, where 4.4 are expected ([validation.json](validation.json)).
- The remainder's mean agrees with NumPy to 1e-12. Single paths differ by up to 7.3e-12, more than the 1e-12 aimed for. In 40-digit arithmetic, on 216 paths, the largest error was 1.1e-13 for the kernel and 4.2e-11 for NumPy.
- Normals come from 32-bit words. This biases E[exp(0.2 Z)] by a relative 2.0e-12; the sampling error at 2^30 paths is 6e-6.

## What did not work

- Exponentials of a running sum, instead of products of small steps: 18% to 27% slower.
- Sharing a division between vectors, and other tile sizes for the estimators: no gain beyond the spread.
- A whole Heston price gains only 1.82 times, because NumPy still draws the variance. The `qe` scheme is now compiled as well (6.1 to 9.5 times faster); the exact scheme is not.
- The first remainder was wrong by up to 9e-11 of the mean, because a small polynomial error was amplified. It is fixed.
- The Linux branch of the instruction check has not been run.

All attempts are in [KERNEL_LOG.md](../../benchmarks/KERNEL_LOG.md).

    python -m benchmarks.validate_reference --output results/native-kernel-v2
    python -m benchmarks.kernel_bench run --output results/native-kernel-v2 --baseline PASS1.pyd
    python -m benchmarks.kernel_bench table --output results/native-kernel-v2

The timings are from commit ff258ad. Folders were removed from the recorded command.
