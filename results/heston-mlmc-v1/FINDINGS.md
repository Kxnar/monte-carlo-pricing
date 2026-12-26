# Heston Asian puts: is multilevel Monte Carlo still worth it once good controls are in place?

**Not for one-year contracts, down to an error of 0.001 on a spot of 100.** Three controls with exactly known means (the arithmetic average, the geometric average and the geometric put) remove most of the noise and almost all of the time-stepping error. One variance step per month is then enough, and multilevel has no bias left to remove. Multilevel does pay without controls, and it may pay in the ten-year case.

The quantity is the discretely monitored arithmetic Asian put under the exact Heston dynamics. Cases A (mild), B (equity-like), C (hard) and D (ten years) and their reference prices are those of [heston-reference-v1](../heston-reference-v1/FINDINGS.md). Brackets hold standard errors. [DETAILS.md](DETAILS.md) has the coupling, the failures, the limits and the commands.

## The control helps only if it shares the bias

Shift of the price between 1 and 32 steps per month on common paths, at the strike where it is largest. Prices and errors are in currency units for a spot of 100 (`bias.csv`, 2^24 paths).

| Scheme | Case | no control | geometric put | three controls |
|---|---|---:|---:|---:|
| Euler | B | 0.1596 (0.0007) | -0.0086 (0.00004) | 0.0054 (0.00002) |
| Euler | C | 1.0654 (0.0013) | -0.1079 (0.0001) | 0.0329 (0.0001) |
| QE | C | -0.0189 (0.0006) | -0.0012 (0.00005) | -0.00019 (0.00004) |
| exact variance | C | -0.0116 (0.0001) | -0.00077 (0.00001) | -0.00008 (0.00001) |

**Where the control loses.** With Euler in case C at strike 120, the geometric put turns a shift of 0.0137 (0.0017) into -0.1079 (0.0001). Case B at strike 120 behaves the same way at one step per month. Euler gets the mean of the arithmetic average right, with an error of -0.0020 (0.0030), and that of the geometric average wrong, by -0.1219 (0.0031) (`bias/C-euler.json`). A deep in-the-money put depends almost only on the first, so the control brings in an error that was not there. Adding the arithmetic average as a control removes nearly all of it.

## Time to an error of 0.001

Predicted single-thread seconds at strike 100, one level / multilevel (`summary.csv`, wall clock, pilot not included):

| Scheme, controls | A | B | C | D |
|---|---:|---:|---:|---:|
| exact variance, none | 188 / 78 * | 338 / 122 * | 1,050 / 150 * | 42,200 / 3,820 * |
| exact variance, geometric put | 0.071 / same | 0.14 / same | 0.71 / 0.51 | 175 / 93 * |
| exact variance, three | 0.023 / same | 0.028 / same | 0.014 / same | 131 / 68 * |
| QE, three | 0.027 / same | 0.028 / same | 0.017 / same | 463 / 231 * |
| Euler, three | 0.047 / 0.081 | 0.059 / 0.21 | 0.13 / 0.84 | bias not certified |

"Same" means that the multilevel plan chose a single level. A star marks plans that were too long to run 50 times, so their error was not checked. All others were run.

- **Controls matter more than levels.** With exact variances in case C, multilevel saves a factor of 7 without controls. The three controls save a factor of about 77,000.
- **Multilevel loses with Euler and three controls**, by a factor of 6.7 in case C, because its corrections hardly shrink from level to level.
- **With three controls in A to C, the pilot costs far more than the answer.** It takes 6 to 27 seconds there, and 15 to 56 seconds in D. One pilot serves every strike, control set and target of a case and scheme.
- **QE and exact variances are close in A and B, but not in C.** With three controls, QE takes 0.95 to 1.16 times as long in A and B, which is within the timing noise. In C it takes 1.27 to 2.72 times as long. The largest factor is at strike 80, where its pilot asked for two steps per month.

![Predicted time against target error](cost.svg)

The gain in case D comes from the pilot. Its 2^16 paths cannot prove that the bias is small, so the rule asks for finer grids. The bias grid, with 2^22 paths, accepts one step per month at 0.001 for every strike in D with exact variances and three controls. From that grid, `crossover.csv` predicts that multilevel first saves more than 5% at a target of 0.0001 or below in A to C, and of 0.0005 to 0.0002 in D. Nothing was run there.

## Next to the split estimator

[split-v1](../split-v1/FINDINGS.md) steps only a small remainder in time. The shift of that remainder from one to four steps per month is at most 9e-6 in A to C where it could be resolved, and up to 1.4e-4 in D. Its variance is also far smaller: in case C at strike 100 it is 11,800,000 times below plain simulation, against 7,400 times for the three controls. Multilevel could help it only for targets near the size of that bias, roughly 1e-5 for one year and 1e-4 for ten. The two were not combined, so this is an inference and not a measurement. For these contracts the split is the better tool. Multilevel keeps its place for payoffs with no close relative of known mean.
