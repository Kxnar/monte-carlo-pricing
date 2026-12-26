# Heston reference prices: what was run and what it shows

These are the prices of arithmetic Asian puts under Heston that later error measurements use. They come from the deterministic recursion derived in `docs/REFERENCE_PRICES.md`, section 3, and carry no sampling error. Each case is one JSON file holding every run, its settings and the source hashes.

    python benchmarks/heston_reference.py --case A --output results/heston-reference-v1

## Cases

The four cases and their settings were fixed in the script before the recorded runs. An earlier set, made with an abrupt frequency cut-off, was discarded when case C turned out to depend on the cut-off by 0.014 (see the derivation note). All four cases were then run again with the corrected code at commit `164cb8b`.

| Case | v0 | kappa | theta | xi | rho | rate | 2 kappa theta / xi^2 | Fixings |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A, mild | 0.04 | 2 | 0.04 | 0.3 | -0.7 | 0.03 | 1.78 | 12 monthly |
| B, equity-like | 0.0175 | 1.5768 | 0.0398 | 0.5751 | -0.5711 | 0 | 0.38 | 12 monthly |
| C, hard | 0.04 | 0.5 | 0.04 | 1 | -0.9 | 0 | 0.04 | 12 monthly |
| D, long | 0.0175 | 1.5768 | 0.0398 | 0.5751 | -0.5711 | 0.03 | 0.38 | 120 monthly |

When the ratio in the eighth column is below one, the variance can reach zero.

## Prices

Spot is 100.

| Case | K = 80 | K = 100 | K = 120 | Largest change on refinement |
|---|---:|---:|---:|---:|
| A | 0.259024981 | 3.970886534 | 18.038395652 | 3.1e-12 |
| B | 0.224265580 | 3.368387966 | 20.035456717 | 5.7e-11 |
| C | 0.7923505 | 3.2840862 | 20.0014756 | 3.2e-8 |

| Case | K = 60 | K = 80 | K = 100 | K = 120 | K = 140 | Largest change on refinement |
|---|---:|---:|---:|---:|---:|---:|
| D | 0.533761815 | 2.118527618 | 5.816439260 | 12.455157143 | 22.161808576 | 2.4e-10 |

"Largest change" compares the base run with runs that refine one setting at a time: the frequency cut-off, the number of variance nodes, the width of the grid and, in case C, the upper limit on the variance. It is evidence of convergence and not a proven bound.

As a separate check, varying several settings together moved the prices by up to 2.4e−10 for B and 3.4e−8 for C. Both exceed the corresponding changes above. The joint check used `h=0.075`, `chunk=32` and (frequency, variance nodes, half-range) of (1050, 60, 3.8) for B and (1550, 68, 4) for C, with `variance_max=20` for C. These differences are small relative to the simulation targets of 1e−5 and above.

The step `h` of the final integral was checked afterwards, with `--grid-step`, because the ladder had left it out. Going from the 0.1 used here to 0.07 changes no price by more than 5.1e-12 in any case. Coarser steps of 0.14 and 0.2 give errors of about 4e-8 and 3e-5, the exponential fall expected of the trapezoidal rule. These runs are in `step-A.json` to `step-D.json`.

## Independent simulation

A simulation that shares only the model parameters and the known means of its control variates tests the same prices. It draws the variance from its exact distribution, uses 320,000 paths at each of 1, 2 and 4 steps per month, and takes a block of 20,000 paths as one observation.

| Case | Comparisons | Largest abs(z) | Standard errors |
|---|---:|---:|---|
| A | 9 | 1.31 | 1.5e-4 to 3.1e-4 |
| B | 9 | 1.38 | 1.0e-4 to 3.5e-4 |
| C | 9 | 1.64 | 2.7e-5 to 3.1e-4 |
| D | 15 | 2.07 | 1.0e-3 to 2.4e-3 |

One of the 42 comparisons lies beyond 1.96, where about two would be expected by chance. Comparisons within a case share paths across strikes, so they are not independent. The simulation confirms the prices to about three or four decimals. The further digits rest on the refinement runs alone. With 16 blocks, each standard error is itself uncertain by about 18%.

## A published table that does not match

Case D has the parameters of a table by Zeng and Kwok (2013), which QuantLib's test suite quotes to four decimals. The table lists calls, obtained here from the puts by parity. "Simulation" pools the three step sizes and is converted in the same way.

| Strike | Quoted | This work | Difference | Simulation minus quoted, in standard errors |
|---:|---:|---:|---:|---:|
| 60 | 42.5990 | 42.5866 | -0.0124 | -17.5 |
| 80 | 29.3698 | 29.3550 | -0.0148 | -15.1 |
| 100 | 18.2360 | 18.2366 | +0.0006 | 1.1 |
| 120 | 10.0565 | 10.0589 | +0.0024 | 3.2 |
| 140 | 4.9609 | 4.9492 | -0.0117 | -10.6 |

The simulation supports the prices here. The reason for the difference is not known. The values were taken from QuantLib's test file and not from the paper, whose method may differ. Different fixing dates do not explain it: five other conventions, tried later, widen the largest gap from 0.015 to between 0.11 and 0.28 ([check](../verify-references-v1/FINDINGS.md)). QuantLib accepts differences of up to 0.03 in that test, so it does not contradict either set.

## Limits

- The timings in the files were taken while other jobs were running. They are not benchmarks.
- The method covers fixings starting after time zero and constant parameters. These records hold prices only; the code has since gained exact deltas and gammas.
- Machine: Intel family 6 model 165, Windows 11, Python 3.14.6, NumPy 2.5.4, SciPy 1.18.1, one BLAS thread.
