# Error against time

**At a price RMSE of 0.0001, the smoothed split met the target on four of six contracts. The textbook geometric control met it on none within the tested budgets.** At 0.001 the counts were six and two. These are point estimates from 32 independent runs per budget.

Each run priced an arithmetic Asian put on a spot of 100. The times include the known means, any pilot and the simulation. Errors are measured against [deterministic reference prices](../../docs/REFERENCE_PRICES.md).

![Error against time for six contracts](frontier.svg)

## Seconds to a given error

Each entry is the median wall time at the first tested budget whose root mean square error (RMSE) met the target. A dash means no tested budget qualified. There is no interpolation between budgets. Near the cutoff, sampling noise can change which budget qualifies. The figure shows bootstrap intervals. The control and both split variants use exact variance draws at the fixing dates under Heston. The Sobol’ variant uses a quadratic-exponential approximation instead.

The simulations used 1,024, 4,096, 16,384 and 65,536 evaluation paths. The recursion used five increasingly fine grids. The two Black-Scholes contracts have 12 monthly fixings or 52 fixings over two years at 45% volatility. B and C are [one-year Heston cases](../heston-reference-v1/FINDINGS.md), with the strike after the hyphen.

| Contract | RMSE target | Plain | Textbook control | Three controls | Split | Smoothed split | Sobol' split | Recursion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| monthly-K100 | 1e-02 | — | 0.00598 | 0.00588 | 0.000479 | 0.00151 | 0.00526 | 0.00162 |
| monthly-K100 | 1e-03 | — | 0.0218 | 0.00991 | 0.000479 | 0.00151 | 0.00526 | 0.00162 |
| monthly-K100 | 1e-04 | — | — | — | 0.0162 | 0.00151 | 0.00526 | 0.00162 |
| monthly-K100 | 1e-05 | — | — | — | — | 0.076 | 0.00526 | 0.00162 |
| stress-52 | 1e-02 | — | 0.0444 | 0.108 | 0.00138 | 0.00513 | 0.0104 | 0.0138 |
| stress-52 | 1e-03 | — | — | — | — | 0.127 | 0.0104 | 0.0138 |
| stress-52 | 1e-04 | — | — | — | — | — | 0.0341 | 0.0138 |
| stress-52 | 1e-05 | — | — | — | — | — | 0.13 | 0.0138 |
| B-100 | 1e-02 | — | 0.0311 | 0.031 | 0.00814 | 0.00929 | 0.0225 | 0.214 |
| B-100 | 1e-03 | — | — | 0.126 | 0.00814 | 0.00929 | 0.0225 | 0.214 |
| B-100 | 1e-04 | — | — | — | 0.104 | 0.00929 | 0.0225 | 0.884 |
| B-100 | 1e-05 | — | — | — | — | — | 0.0719 | 0.884 |
| B-80 | 1e-02 | 0.0989 | 0.0332 | 0.0327 | 0.0139 | 0.0149 | 0.0282 | 0.219 |
| B-80 | 1e-03 | — | 0.131 | 0.131 | 0.0182 | 0.0149 | 0.0282 | 0.219 |
| B-80 | 1e-04 | — | — | — | — | 0.178 | 0.0796 | 0.903 |
| B-80 | 1e-05 | — | — | — | — | — | — | 0.903 |
| C-100 | 1e-02 | — | 0.0483 | 0.0293 | 0.0103 | 0.0114 | 0.0242 | 0.886 |
| C-100 | 1e-03 | — | — | 0.0483 | 0.0103 | 0.0114 | 0.0242 | 0.886 |
| C-100 | 1e-04 | — | — | — | 0.0928 | 0.0114 | 0.0242 | 4.58 |
| C-100 | 1e-05 | — | — | — | — | 0.158 | 0.259 | 4.58 |
| C-80 | 1e-02 | — | 0.0374 | 0.0339 | 0.0197 | 0.0207 | 0.034 | 0.905 |
| C-80 | 1e-03 | — | — | — | 0.0399 | 0.0207 | 0.034 | 0.905 |
| C-80 | 1e-04 | — | — | — | — | — | — | 4.28 |
| C-80 | 1e-05 | — | — | — | — | — | — | 4.28 |

At the finest Black-Scholes settings the recursion repeats the reference calculation. Zero difference there only confirms agreement. The smallest Heston differences are comparable to the changes seen when refining the reference grid.

## Why the extrapolation failed

An earlier table extrapolated the textbook times from at most 65,536 paths. It treated the whole RMSE as proportional to the inverse square root of the path count. This would shrink a fixed time-stepping bias along with the sampling noise. In fact, mean square error equals sampling variance plus squared bias.

In C-100 the projection called for 40,632,049 paths to reach 0.0001. A check at that budget gave 3.28328016 against 3.28408619, an error of −0.000806 or −9.4 reported standard errors. The variance at monthly dates is sampled exactly, but the integrated variance between dates is approximated by the trapezoidal rule. The simulated geometric put therefore has a different mean from the continuous-time control. More paths do not remove that difference.

For a fixed pilot slope β, the residual bias equals the monthly arithmetic put error minus β times the monthly geometric put error. The two errors in C-100 were approximately −0.011632 and −0.011789 when the monthly transition was integrated numerically. Across the 128 recorded pilot seeds, β ranged from 0.9161 to 0.9278. The resulting bias ranged from −0.000832 to −0.000693, already larger than the target in every case.

To repeat this single diagnostic with the recorded seed scheme, run from the repository root. It is separate from the timing grid.

```sh
python -c "import sys; sys.path.insert(0, 'benchmarks'); from frontier import estimate; print(estimate('C-100', 'geometric', 40632049, 734)[:2])"
```

## Reading the comparison

- **Setup matters.** The control fits its coefficient on 16,384 pilot paths. The recorded implementation also constructs the two extra controls and fits the three-control regression, even when only the geometric control is used. Its times describe that implementation. New runs fit and evaluate only the requested controls. The recorded times have been left unchanged. The split has coefficient one and needs no pilot.
- **The best method varies.** At 0.0001 the recursion took 14 ms for the 52-date Black-Scholes put. The smoothed split missed the target there. For Heston B at strike 80, the Sobol’ split reached it in 80 ms and the random split with smoothing in 178 ms.
- **Bias also affects the split.** Under Heston only the small remainder is simulated in steps. For C-100 the Sobol’ estimate at 65,536 paths still has a mean error of −6.8e-6 with a standard error of 1.0e-6. See the [bias study](../split-v1/FINDINGS.md).

## How it was run

- Grid fixed before the run: 6 simulation methods, 4 budgets (2^10 to 2^16 paths), 32 runs each, and 5 recursion settings with 5 runs each, in a random order. All 793 runs per contract are recorded.
- Desktop PC with an Intel Core i9-10900K, Windows, one BLAS thread, on 25 December 2026. Before each contract the load from other programs was 8 to 28%. CPU and wall-clock seconds agree to within 1% over each contract, so the runs rarely waited for a core.
- Pilot and evaluation use separate random streams. Refining the Heston reference grids changed prices by at most 3.2e-8 ([how they were checked](../../docs/REFERENCE_PRICES.md)).

Rebuild the table from the checked-in JSON without rerunning the simulations.

```sh
python benchmarks/frontier.py targets --output results/frontier-v1
```

For a fresh run use a new output folder and one BLAS thread. The script selects NumPy explicitly and records coarse recursion settings refused by the current reference checks in `refusals`. The figure also needs Matplotlib.

```sh
python benchmarks/frontier.py run --output local-results/frontier
python benchmarks/split_figures.py --frontier local-results/frontier
```
