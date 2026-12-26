# Error against time

**At a price RMSE of 0.0001, the smoothed split met the target on four of six contracts. The textbook geometric control met it on none within the tested budgets.** At 0.001 the counts were six and two. These are point estimates from 32 independent runs per budget.

Each run priced an arithmetic Asian put on a spot of 100. The times include the known means, any pilot and the simulation. Errors are measured against [deterministic reference prices](../../docs/REFERENCE_PRICES.md).

![Error against time for six contracts](frontier.svg)

## Times where both methods reached the target

Each entry is the median wall time at the first tested budget whose root mean square error (RMSE) met the target. Only contract and target pairs reached by both the geometric control and the smoothed split are included. There is no interpolation between budgets. Near the cutoff, sampling noise can change which budget qualifies. The figure shows bootstrap intervals. The control and both split variants use exact variance draws at the fixing dates under Heston. The Sobol’ variant uses a quadratic-exponential approximation instead.

The simulations used 1,024, 4,096, 16,384 and 65,536 evaluation paths. The recursion used five increasingly fine grids. The two Black-Scholes contracts have 12 monthly fixings or 52 fixings over two years at 45% volatility. B and C are [one-year Heston cases](../heston-reference-v1/FINDINGS.md), with the strike after the hyphen.

| Contract | RMSE target | Textbook control (s) | Smoothed split (s) |
|---|---:|---:|---:|
| monthly-K100 | 1e-02 | 0.00598 | 0.00151 |
| monthly-K100 | 1e-03 | 0.0218 | 0.00151 |
| stress-52 | 1e-02 | 0.0444 | 0.00513 |
| B-100 | 1e-02 | 0.0311 | 0.00929 |
| B-80 | 1e-02 | 0.0332 | 0.0149 |
| B-80 | 1e-03 | 0.131 | 0.0149 |
| C-100 | 1e-02 | 0.0483 | 0.0114 |
| C-80 | 1e-02 | 0.0374 | 0.0207 |

## Direct comparison at 0.0001

For the 12-fixing Black-Scholes put, [32 held-out pairs](held-out-prices.csv) gave price RMSEs of **0.0000778 for the control** at 4,000,000 evaluation paths and **0.0000858 for the smoothed split** at 1,024 paths. These are observed errors against 4.036811337992892, including any bias. The control budget was deliberately conservative. These results establish feasibility at both budgets, not minimum path counts.

The price-only record uses runs 23,000–23,031 of `frontier.estimate` at commit `d73e5e5`, root seed 20261229, Python 3.13 and NumPy 2.5.5. It contains no timings. For a fresh timing comparison on a quiet machine, run

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/matched_accuracy.py --output local-results/matched.json
```

The script discards a warm-up, alternates the order over 32 pairs with new seeds and includes setup and the control pilot. It saves every price, sampling standard error and time. It reports median times and the median paired ratio only if both observed RMSEs meet the target. Final timing is pending.

At the finest Black-Scholes settings the recursion repeats the reference calculation. Zero difference there only confirms agreement. The smallest Heston differences are comparable to the changes seen when refining the reference grid.

## Why the extrapolation failed

An earlier table extrapolated the textbook times from at most 65,536 paths. It treated the whole RMSE as proportional to the inverse square root of the path count. This would shrink a fixed time-stepping bias along with the sampling noise. In fact, mean square error equals sampling variance plus squared bias.

In C-100 the projection called for 40,632,049 paths to reach 0.0001. A check at that budget gave 3.28328016 against 3.28408619, an error of −0.000806 or −9.4 reported standard errors. The variance at monthly dates is sampled exactly, but the integrated variance between dates is approximated by the trapezoidal rule. The simulated geometric put therefore has a different mean from the continuous-time control. More paths do not remove that difference.

For a fixed pilot slope β, the residual bias equals the monthly arithmetic put error minus β times the monthly geometric put error. The two errors in C-100 were approximately −0.011632 and −0.011789 when the monthly transition was integrated numerically. Across the 128 recorded pilot seeds, β ranged from 0.9161 to 0.9278. The resulting bias ranged from −0.000832 to −0.000693. Its root mean square was 0.000759, about 7.6 times the 0.0001 target. No number of evaluation paths reaches that target with these monthly steps and pilot slopes.

The [independent diagnostic](../../benchmarks/heston_diagnostics.py) replays the pilot slopes and subtracts the split bias from the control bias. The unknown arithmetic mean cancels, leaving the change in the known part minus β times the change in the geometric put. Its RMS is 0.000759. The split bias in this case was below 0.000001 on two refined grids. Run `python benchmarks/heston_diagnostics.py` to verify the difference and the coverage counts.

To repeat the single large-budget check with the recorded seed scheme, run from the repository root. It is separate from the timing grid.

```sh
python -c "import sys; sys.path.insert(0, 'benchmarks'); from frontier import estimate; print(estimate('C-100', 'geometric', 40632049, 734)[:2])"
```

## Reading the comparison

- **Setup matters.** The control fits its coefficient on 16,384 pilot paths. The recorded implementation also constructs the two extra controls and fits the three-control regression, even when only the geometric control is used. Its times describe that implementation. New runs fit and evaluate only the requested controls. The recorded times have been left unchanged. The split has coefficient one and needs no pilot.
- **Bias also affects the split.** Under Heston only the small remainder is simulated in steps. For C-100 the Sobol’ estimate at 65,536 paths still has a mean error of −6.8e-6 with a standard error of 1.0e-6. See the [bias study](../split-v1/FINDINGS.md).

## How it was run

- Grid fixed before the run: 6 simulation methods, 4 budgets (2^10 to 2^16 paths), 32 runs each, and 5 recursion settings with 5 runs each, in a random order. All 793 runs per contract are recorded.
- Desktop PC with an Intel Core i9-10900K, Windows, one BLAS thread, on 25 December 2026. Before each contract the load from other programs was 8 to 28%. CPU and wall-clock seconds agree to within 1% over each contract, so the runs rarely waited for a core.
- Pilot and evaluation use separate random streams. Refining one Heston reference setting at a time changed prices by at most 3.2e-8 ([how they were checked](../../docs/REFERENCE_PRICES.md)).

Rebuild the table from the checked-in JSON without rerunning the simulations.

```sh
python benchmarks/frontier.py targets --output results/frontier-v1
```

For a fresh run use a new output folder and one BLAS thread. The script selects NumPy explicitly and records coarse recursion settings refused by the current reference checks in `refusals`. The figure also needs Matplotlib.

```sh
python benchmarks/frontier.py run --output local-results/frontier
python benchmarks/split_figures.py --frontier local-results/frontier
```
