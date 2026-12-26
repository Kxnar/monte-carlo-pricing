# Compiled kernels on whole prices, pass 3

**Across 30 directly timed price and Greek workloads, the C++ kernels reduced median wall time by factors of 3.45 to 14.96 (geometric mean 7.70).** Another 30 workloads required more than 16,384 paths. Their timings are projections from that budget, keeping the known-part cost fixed and scaling the remaining cost linearly.

Before pass 3, public pricing functions still ran in NumPy, and `heston_known_part` and `split_greeks.remainder_derivatives` were uncompiled. Profiling the six `frontier.py` contracts at standard errors `1e-3`, `1e-4` and `1e-5` ([profile-before.md](profile-before.md)) showed that the Fourier integral took 70%–100% of Heston time at `1e-3` (10–28 ms for prices, 57–193 ms for Greeks), while the remainder and variance paths dominated at `1e-5`.

## Whole-price time before and after

Wall-clock milliseconds based on 15 interleaved repeats per measured budget in one process, comparing `backend="numpy"` against `backend="native"` (full 60-cell table with quartiles and CPU times in [table.md](table.md), [benchmark.json](benchmark.json)). The largest difference in the price component at the measured budgets was `1.07e-14`. The target SE sizes the paths for the price. It is not an observed RMSE or a target for the Greeks.

In the summary below, the `1e-5` column is entirely extrapolated. At `1e-4` the stress-52 and both strike-80 rows are extrapolated, including their Greek calls. The full table lists both path counts.

| Contract | Entry | SE `1e-3` (ms) | SE `1e-4` (ms) | SE `1e-5` (ms) | Speedup |
|---|---|---:|---:|---:|---:|
| `monthly-K100` | price | 0.67→0.19 | 0.97→0.26 | 85.6→12.0 | 3.45x–7.11x |
| `monthly-K100` | greeks | 1.29→0.32 | 1.81→0.42 | 152→25.5 | 3.99x–5.98x |
| `stress-52` | price | 43.5→4.60 | 4,610→400 | 474,705→41,138 | 9.46x–11.54x |
| `stress-52` | greeks | 123→10.9 | 12,770→901 | 1,087,370→85,289 | 11.29x–14.17x |
| `B-100` | price `exact`/`qe` | 8.51→1.31 / 11.9→0.89 | 12.6→2.47 / 11.2→1.08 | 231→115 / 284→59.4 | 2.01x–6.49x / 4.79x–13.28x |
| `B-100` | greeks `exact`/`qe` | 49.0→3.91 / 46.8→3.13 | 52.6→4.91 / 48.3→3.45 | 406→141 / 372→69.9 | 2.88x–12.54x / 5.33x–14.96x |
| `B-80` | price `exact`/`qe` | 14.7→2.43 / 17.3→2.19 | 87.6→38.0 / 94.0→18.3 | 7,325→3,570 / 7,376→1,559 | 2.05x–6.04x / 4.73x–7.92x |
| `C-100` | price `exact`/`qe` | 11.8→1.84 / 12.3→1.30 | 12.8→2.33 / 13.5→1.46 | 198→85.8 / 193→38.2 | 2.31x–6.42x / 5.06x–9.48x |
| `C-80` | price `exact`/`qe` | 25.7→5.33 / 24.7→4.08 | 269→118 / 264→53.1 | 23,833→11,125 / 24,888→4,963 | 2.14x–4.82x / 4.97x–6.05x |
| `C-80` | greeks `exact`/`qe` | 150→24.6 / 150→22.8 | 566→169 / 457→86.6 | 32,063→13,177 / 28,570→5,711 | 2.43x–6.09x / 5.00x–6.57x |

Geometric means including the 30 extrapolations are **4.42x** wall (4.40x CPU) across GBM + Heston `exact` prices, **6.81x** wall (7.02x CPU) with Heston `qe`, and **5.85x** wall (5.92x CPU) across all 60 cells.

## Where it loses and what went wrong

- **Exact Heston variance stays in NumPy.** At `1e-5`, the projections with `rng.noncentral_chisquare` put `scheme="exact"` at 2.0x–2.3x. `scheme="qe"` reaches 4.7x–5.1x with 1-step/month bias under `1e-5` on `B-100`, `B-80` and `C-100` ([split-v1](../split-v1/FINDINGS.md)).
- **NumPy normals limit GBM.** Keeping `rng.standard_normal` for `1e-10` pathwise parity leaves ~50% of compiled GBM time in NumPy normals (Philox AVX2 normals are 3.1x–3.5x faster).
- **Pass-2 audit bugs fixed.** In `smooth_kernel.hpp`, Newton on `P_10(d)` bounced into `|d * beta| <= 0.25` on spikes and 10-year high-vol paths (>400% error, negative outputs), and `exp` clamping at `-708` caused spurious underflow values and silent `NaN` on overflow. Both are fixed with regression tests.
- **Rejected known-part ideas.** Larger `sinh` scale (0.72x–0.78x on OTM due to the `z=0` pole), Gaussian saddle contour (0.87x–0.91x), and early halving stop (`1.25e-8` error) all failed; compiled C++ Riccati gave 6.0x–15.8x (max error `3.14e-15` on 500 random sets, `1.70e-16` on ten 40-digit references).

## How it was run

Windows 11, Intel Core i9-10900K, one thread (`OPENBLAS_NUM_THREADS=1`), MSVC 19.44, Python 3.14.6, NumPy 2.5.4, via `quiet.ps1` (25% background load). Full log: [KERNEL_LOG.md](../../benchmarks/KERNEL_LOG.md).

```sh
python benchmarks/profile_whole_price.py run --output results/native-kernel-v3
python benchmarks/whole_price_bench.py run --output results/native-kernel-v3
```
