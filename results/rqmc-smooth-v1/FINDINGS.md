# Sobol' points on the smoothed split

**Under Black-Scholes, scrambled Sobol' points cut the error of the smoothed split another 35 to 93 times at 4,096 paths. Under Heston they cut it 1.7 to 14 times, and where rare paths carry the variance their error bars are too narrow.**

The split leaves a small remainder to simulate, and smoothing makes it a smooth function of the path. This study replaces the random paths by scrambled Sobol' points (randomised quasi-Monte Carlo) and asks what is still gained.

![Error against the number of paths, random and Sobol' paths](rmse-vs-n.svg)

| Case | Error, random paths | Error, Sobol' points | Gain (95% interval) | Error falls like n to the power |
|---|---:|---:|---:|---:|
| Black-Scholes, 12 dates, at the money | 1.8e-5 | 4.7e-7 | 37 [26, 53] | -0.89 |
| Black-Scholes, 52 dates, high volatility | 4.9e-4 | 1.4e-5 | 35 [24, 48] | -0.98 |
| Heston A, at the money | 4.3e-5 | 7.4e-6 | 5.8 [4.5, 7.6] | -0.70 |
| Heston B, at the money | 3.3e-5 | 1.0e-5 | 3.2 [2.2, 5.2] | -0.74 |
| Heston C, strike 80 | 5.2e-4 | 3.0e-4 | 1.7 [1.2, 2.6] | -0.47 |

Root-mean-square errors at 4,096 paths over 32 repeats. Random paths have the power -0.5. [All 14 contracts](DETAILS.md).

## Why

- **Smoothing is what makes it work.** On the split without smoothing, Sobol' points gain 0.6 to 1.5 times, that is, nothing. The remainder jumps at a boundary that few paths reach.
- **Black-Scholes is almost one-dimensional.** One coordinate enters 84 to 96% of the variance, and Sobol' points are very even in one dimension.
- **Heston is not.** The random variance mixes coordinates. In the hardest case, C at strike 80, one path in a thousand carries 81% of the variance, and even points do not help with that.
- **The error cannot fall much faster than 1/n**, because the remainder is unbounded for extreme paths. The measured powers agree with this under Black-Scholes. The argument is a heuristic, not a proof.

## Where it fails

- **Heston C at strike 80.** Nominal 95% intervals from 8, 16 or 32 randomisations hold 82 to 88% of the time with 64 points and 90 to 94% with 256.
- **Without widened tails**, 8 randomisations also cover too little under Black-Scholes: 90 to 92%. Drawing the first two coordinates from a normal with 1.3 times the standard deviation, and weighting, brings this to 94 to 95%.
- **Time-stepping bias becomes visible.** With one variance step per month it is at most 9e-6 in eight of nine Heston cells and 2.1e-4 ± 0.7e-4 in the ninth (C, strike 80). When many randomisations are averaged, two steps are needed.
- **One recorded seed is wrong.** The `root_seed` in the provenance of these files says 20261225; the runs used 20261230. Regenerating a sample from 20261230 gives the recorded errors exactly.

## Cost

Sobol' points make an estimate 1.3 to 1.4 times slower. In error² × seconds the gain over random paths is about 1,900 and 1,100 for the two Black-Scholes cases above and 11, 9 and 2 for Heston A, B and C at the money. These come from 32 repeats, so they are orders of magnitude.

The scrambling, the choice of coordinates, the pilot runs and every table are described in [DETAILS.md](DETAILS.md).
