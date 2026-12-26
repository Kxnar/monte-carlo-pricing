# Native Asian Put Kernel — Pass 1 Engineering Log

## Estimator & Cost Specification

- **Quantity estimated**: Risk-neutral price of a discretely monitored arithmetic-average Asian put under GBM,
  $$\text{Price} = e^{-rT}\,\mathbb{E}\!\left[\max\!\left(K - \frac{1}{m}\sum_{j=1}^m S_{t_j},\,0\right)\right].$$
- **Estimators**:
  1. `iid`: Plain Monte Carlo average of discounted arithmetic put payoffs. Unbiased; one independent observation = 1 path.
  2. `antithetic`: Average of discounted arithmetic put payoffs over antithetic shock pairs $(Z, -Z)$. Unbiased by symmetry of $Z \sim \mathcal{N}(0, I_m)$; one independent observation = 1 antithetic pair (2 paths).
  3. `geometric_cv`: Control variate $X - \hat\beta\,(Y - \mathbb{E}[Y])$ where $Y$ is the discounted geometric-average put payoff, $\mathbb{E}[Y]$ is computed in closed form (`mcpricing.asian.geometric_put`), and $\hat\beta$ is fitted on an independent pilot stream (`STREAM_PILOT = 1`, distinct seed) and frozen before production (`STREAM_PRODUCTION = 0`). Unbiased conditional on the frozen $\hat\beta$; one independent observation = 1 production path.
- **Costs counted**: Wall-clock time per production estimate (`seconds`) and normalized per path-fixing (`ns / (n_paths * n_fixings)`), excluding one-off pilot fitting (reported separately when relevant) and excluding any vega terms (unlike `mcpricing.gbm.path_summaries`). Headline speedups compare against a price-only, L2-blocked, in-place NumPy baseline (`price_asian_numpy_price_only` in `benchmarks/kernel_bench.py`), not just the reference `mcpricing.asian.price_asian` (which also computes pathwise vega).

## Architecture & Accuracy Summary

- **Code layout**: Scalar (`ScalarSimd`, `width=1, tile=1`) and AVX2+FMA (`Avx2Simd`, `width=4, tile=64`) are two instantiations of the same templated path/tile/chunk engine in `native/kernel_impl.hpp`. Only `native/kernel_avx2.cpp` is compiled with `/arch:AVX2` (MSVC) or `-mavx2 -mfma` (GCC/Clang); `native/kernel_scalar.cpp` and `native/bindings.cpp` use baseline ISA flags, and AVX2 entry points are marked `noinline` and dispatched via a runtime CPUID + OSXSAVE/XGETBV check.
- **RNG**: Counter-based Philox4x32-10 keyed by the 64-bit seed `(k0, k1)` with counter `(obs_lo, obs_hi, fixing_pair_idx, stream_tag)`. Each 128-bit output produces two symmetric 52-bit uniforms $(k + \tfrac{1}{2}) 2^{-52} \in [2^{-53}, 1 - 2^{-53}]$ with exact symmetry $u(k) + u(2^{52}-1-k) = 1$. Verified against all three published Random123 `tests/kat_vectors` vectors.
- **Inverse normal CDF**: Wichura AS 241 (1988). Measured maximum error across 24,015 points spanning $[10^{-300}, 1 - 10^{-16}]$ (saved in `results/native-kernel-v1/reference_validation.json`):
  - **Scalar** vs `scipy.special.ndtri`: max rel error **`8.17e-16`** (max abs `2.13e-14` in deep $10^{-300}$ tail; `3.55e-15` in Philox range $[2^{-53}, 1 - 2^{-53}]$); exact `0.0` difference vs `statistics.NormalDist().inv_cdf`.
  - **AVX2** vs `scipy.special.ndtri`: max rel error **`9.57e-16`** (max abs `2.13e-14` full range; `3.55e-15` in Philox range); max rel error **`7.77e-16`** vs `statistics.NormalDist().inv_cdf`.
- **Deterministic reference validation (`2^24 = 16,777,216` paths, 65,536 pilot paths)**:
  Compared against `mcpricing.convolution.asian_put_reference` on all 6 cases of `mcpricing.workbench.asian_cases()` (full JSON in `results/native-kernel-v1/reference_validation.json`):

| Case | Fixings | Conv. Ref Price | Ref. Refinement | IID z (SE) | Antithetic z (SE) | GeoCV z (SE) |
|---|---:|---:|---:|---:|---:|---:|
| `monthly-K80` | 12 | `0.093399241` | `2.22e-15` | `-0.279` (`1.79e-4`) | `-0.792` (`1.78e-4`) | `-0.077` (`1.71e-5`) |
| `monthly-K100` | 12 | `4.036811338` | `3.55e-14` | `+0.985` (`1.46e-3`) | `-0.072` (`1.07e-3`) | `+1.314` (`3.73e-5`) |
| `monthly-K120` | 12 | `18.381217494` | `9.95e-14` | `-1.337` (`2.69e-3`) | `-0.507` (`3.10e-4`) | `+0.097` (`5.83e-5`) |
| `stress-52` | 52 | `16.312209087` | `2.84e-14` | `-1.514` (`4.33e-3`) | `-0.946` (`2.01e-3`) | `+1.831` (`3.61e-4`) |
| `irregular` | 6 | `7.414150509` | `3.55e-15` | `-0.286` (`1.98e-3`) | `-0.098` (`9.69e-4`) | `+0.628` (`9.97e-5`) |
| `one-fixing` | 1 | `6.457956739` | `0.00e+00` | `+2.580` (`2.28e-3`) | `+0.574` (`1.65e-3`) | `*` (`1.81e-17`) |

  `*` On `one-fixing`, arithmetic and geometric averages are identical pathwise ($X \equiv Y$, $\hat\beta = 1.0$), so the control-variate estimator has zero theoretical variance. Its absolute error against the convolution reference is `9.41e-14` (`1.46e-14` relative), and its reported SE (`1.81e-17`) reflects only IEEE-754 rounding differences (yielding a degenerate ratio `z = +5197`).
- **Determinism & threading**: Fixed `512`-observation chunks merged in chunk order via Chan's parallel moments merge give bitwise-identical `price` and `standard_error` for `threads` in `{1, 2, 3, 4, 6}` on both scalar and AVX2 backends.

## Pass 1 Optimization Log

Hardware: Intel Core i9-10900K @ 3.70 GHz (AVX2+FMA, no AVX-512), Windows 11, MSVC `194435228` (`/O2 /std:c++17 /EHsc`, plus `/arch:AVX2` on `native/kernel_avx2.cpp` only), Python 3.14.6, NumPy 2.5.4.
All intermediate timings below are interleaved medians `[Q1–Q3]` in `ns / path-fixing` on 52 fixings, 65,536 paths, 1 thread (under `bench.lock` during a quiet slot).

| Version | Change | 52f IID (ns/pf) | 52f Antithetic (ns/pf) | 52f GeoCV (ns/pf) | Price-only NumPy IID | Kept? | Notes |
|---|---|---:|---:|---:|---:|---|---|
| `v0` | Portable C++17 scalar baseline (`std::exp`, `std::log`, `std::sqrt`, scalar Philox + Wichura AS241) | `28.14 [28.09–28.37]` | `20.27 [20.19–20.30]` | `28.36 [28.12–28.43]` | `12.40 [12.32–12.48]` | Baseline (scalar path) | Slower than NumPy 2.5.4 because NumPy uses AVX2 SVML `exp` and Ziggurat while MSVC `std::exp`/`std::log` are scalar. |
| `v1` | AVX2+FMA backend: 2-register 4-block Philox (`vpmuludq` + `vpsrlq` + `vpshufd`), 2x unrolled 8-path batching, Estrin deg-12 `exp_pd` (<1 ULP), Estrin `log_normal_pd`, branchless Wichura AS241, single-`exp` antithetic reciprocal `det * Y, det / Y` | `6.41 [6.31–6.55]` | `3.39 [3.34–3.42]` | `6.48 [6.43–6.54]` | `12.53 [12.39–12.74]` | **Yes** | **4.4x** faster than scalar (`v0`), **1.95x–2.58x** faster than price-only NumPy. Component breakdown (52f, 262k paths): `philox=1.23`, `invnorm~=3.84`, `exp=0.89`, `other=0.39` vs NumPy `rng=6.96`, `exp=4.93`, `other=0.56`. |
| `v2` | Philox round rewrite using odd-lane round keys + `vpblendd` to remove `vpsrlq` shifts (plus stack chunk buffers & `noinline` AVX2 guards) | `6.81 [6.76–6.89]` | `3.52 [3.49–3.54]` | `6.89 [6.81–6.91]` | `13.23 [13.03–13.52]` | **Reverted Philox** (kept stack buffers & `noinline`) | **Did not work**: `philox` regressed from `1.23` to `1.52 ns/pf` (+23.6%, or ~+15% after normalizing for slight clock drift seen in NumPy `12.53 -> 13.23`). On Skylake/Comet Lake, 256-bit `vpsrlq` already executes on Ports 0+1, so replacing it with `vpblendd` added 4 uops/round and lengthened the round dependency chain. |
| `v3` | Tiled 64-path Wichura AS241 tail-compaction (central rational on all 64 lanes with Montgomery paired `vdivpd` [1 div / 8 doubles] + bitmask-compacted AVX2 `inv_norm_tail_pd` on only the ~15% tail lanes) + Montgomery paired reciprocal in antithetic (`det / (y0 * y1)`) + unified `Simd` template refactor (`native/kernel_impl.hpp`) | `7.97 [7.18–8.37]` | `3.56 [3.23–4.07]` | `5.88 [5.83–6.28]` | `22.43` | **Yes** | From `results/native-kernel-v1/benchmark.json`, 15 interleaved repeats, same case as the other rows. **Timed under load**: the lead's log reports 69% CPU use by other programs before the run, and price-only NumPy took 22.43 against 12.40 in the `v0` row. Only ratios within this row mean anything: 2.81x (IID), 3.43x (antithetic) and 3.02x (geometric control) against price-only NumPy; the log of `v1` gives 1.95x for IID. At 1,048,576 paths the ratios are 2.64x, 3.85x and 2.74x. Split of IID at 262,144 paths: total 5.55, Philox 1.75, inverse normal 2.10, exp 1.64, other 0.06. |

## Component Breakdown Analysis (`v1` Measured)

At 52 fixings, 262,144 paths, 1 thread (`ns / path-fixing`, median over 11 interleaved repeats):

| Stage | Price-only NumPy | Native AVX2 `v1` | Savings (`ns/pf`) |
|---|---:|---:|---:|
| Exponentials (`exp`) | `4.93` | `0.89` | `4.04` (5.5x faster) |
| RNG + normal transform | `6.96` | `5.07` (`1.23` Philox + `3.84` inv_norm) | `1.89` (1.4x faster) |
| Path arithmetic / payoff / moments | `0.56` | `0.39` | `0.17` |
| **Total IID** | **`12.46`** | **`6.35`** | **`6.11` (1.96x faster)** |

`v1` immediately identified the dominant remaining bottleneck: branchless Wichura AS241 (`3.84 ns/pf`, 60% of total runtime) was computing `log_normal_pd` + `vsqrtpd` + tail polynomials on 100% of draws even though 85% fall in the central region $|p - 0.5| \le 0.425$. That directly motivated `v3`'s 64-path tiled tail-compaction and Montgomery paired `vdivpd`.

## Ideas for Pass 2

1. **Sweep `TILE_PATHS` (`32, 64, 128`) and `DEFAULT_CHUNK_OBS` (`256, 512, 1024`)** on the `v3` tiled kernel once quiet-slot measurements establish the new `inv_norm` vs `philox` vs `exp` split.
2. **Tail compaction micro-architecture**: In `v3`, the ~9.6 tail lanes per 64-path tile are gathered with a `_BitScanForward64` loop and scattered back. Test whether branchless 4-lane permutation compaction (`_mm256_permutevar8x32_epi32` with a 16-entry LUT) reduces branch mispredictions on the tail loop, or whether widening the central rational threshold (e.g. a custom degree-8/8 minimax rational on $|q| \le 0.46$, covering 92% of draws at `< 1e-14` relative error) beats AS241's 85% split.
3. **Division-free `log_normal_pd` inside `inv_norm_tail_pd`**: Currently `log_normal_pd` computes `f = (m - 1) / (m + 1)` with a `vdivpd` before the polynomial. A direct minimax polynomial in $m - 1$ on $[1/\sqrt{2}, \sqrt{2}]$ eliminates that `vdivpd` on Port 0 (worth checking once tail work is measured in `v3`).
4. **Uniform-step schedule specialization**: When `dt_j` is constant across fixings (monthly, weekly), hoist `drift_dt` and `vol_sqrt_dt` into invariant `__m256d` registers outside the fixing loop to avoid per-fixing L1 broadcast loads.
5. **IID early-exit check**: Because $S_j > 0$, `arith_sum` is monotone increasing; for deep-OTM IID puts, skipping remaining fixings once all lanes in a tile exceed `strike_scaled` is exact (invalid for `geometric_cv` because $G \le A$). Measure whether a coarse check (e.g., every 8 fixings) pays off on ATM `K = 100` or only OTM strikes.
6. **ARM64 NEON backend**: Instantiate `native/kernel_impl.hpp` with a `NeonSimd` (`float64x2_t`, `width=2`) wrapper for macOS Apple Silicon without duplicating any path logic.
7. **Do not repeat**: Replacing `vpsrlq` with `vpblendd` + odd-lane keys in AVX2 Philox4x32-10 (`v2`) — already measured as a clear regression on Comet Lake/Skylake.

# Pass 2

## Review of pass 1: defects fixed

| Defect | Consequence | Fix | Check |
|---|---|---|---|
| Inline functions and `std::vector<double>` members compiled in the AVX2 unit had external linkage, as in the baseline units | The linker keeps one copy. Pass 1 worked because the scalar object came first; with the AVX2 object first, `inv_norm_cdf_scalar`, `merge_1d`, `summarize_1d` and `vector::resize` came from it, and the scalar backend would crash without AVX | The AVX2 unit sees plain data and headers with internal linkage, uses no library templates and exports one table, `avx2_kernel` | `native/check_isa.py --reverse`, also in CI: over 100 external symbols before, 1 after; every AVX instruction of our code in the linked file belongs to `kernel_avx2` |
| Link-time code generation (`/GL`, added by setuptools) | Object files held no machine code, so the first defect could not be seen in them | `/GL-` | as above |
| No `try` around the work of a thread; joinable threads destroyed if a later one could not start | An exception such as `bad_alloc` ended the process | `native/parallel.hpp`; kernels no longer allocate | `test_parallel_tasks` |
| 24 bytes kept per chunk until the end | 200 MB for 2^32 paths, growing with the run | Chunks merged in order, 65,536 at a time | by construction |

Found correct: Philox counters (path in words 0 and 1, fixing pair in word 2, stream in word 3), the carry
across 2^32 paths, one antithetic pair counted as one observation, the inverse normal in the tails, the
CPU check. `test_observations_use_the_documented_counters` rebuilds observations from single Philox blocks on
both streams, for 1, 3 and 12 fixings and for path numbers around 2^32 and 2^40.

The parts of the C++ runtime that are linked statically (`vector_algorithms.obj`, 27 AVX instructions) choose
their instructions at run time and are listed, not checked, by the script. The Linux branch of the script has not
been run on this PC, which has no Linux tools; CI will be its first run.

## Plain estimators on one thread

**All numbers in this section were made under load** (other programs used most of the processor). They are
minima over 120 interleaved repeats in one process of the CPU cycles per path and fixing, 16,384 paths, and serve
to compare variants. The recorded benchmark is in `results/native-kernel-v2`.

Where the time went before: of 5.55 ns, inverse normal 2.10, Philox 1.75, exponentials 1.64, rest 0.06 (`v3` above).

| Change | 12 fixings: IID, antithetic, control | 52 fixings: IID, antithetic, control | Kept |
|---|---:|---:|---|
| `v3`, the last build of pass 1 | 24.0, 12.6, 23.9 | 21.5, 11.5, 21.8 | baseline |
| Normals from 32-bit words by the method of Box and Muller; products of small steps; exp(x) and exp(-x) from one pair of polynomials | 17.0, 8.6, 16.7 | 15.2, 7.6, 14.9 | yes |
| Polynomials unrolled by recursion | 13.1, 6.7, 12.8 | 11.1, 5.6, 11.0 | yes |

A second run compared variants of the last row (time relative to it, same order of cells):

| Variant | 12 fixings | 52 fixings | Kept |
|---|---:|---:|---|
| Exponential of a running sum instead of products of small steps | 1.22, 1.18, 1.20 | 1.25, 1.22, 1.27 | no: the products are faster |
| One division shared by two vectors (it helped the inverse normal in `v3`) | 0.99, 0.99, 0.95 | 1.01, 1.00, 0.99 | no: within the spread |
| Tiles of 32 paths | 1.01, 0.98, 0.97 | 1.01, 0.99, 1.00 | no |
| Tiles of 128 paths | 1.00, 0.99, 0.96 | 1.00, 1.02, 0.99 | no |
| Tiles of 256 paths | 0.96, 0.97, 0.94 | 0.99, 0.99, 0.97 | no: 1 to 6%, not separated from the spread; worth a quiet slot |

Why these changes:

- **Normals.** The inverse normal needs a logarithm and a root for 15% of the draws, which had to be collected and
  put back. Box and Muller need one logarithm, one root and two polynomials for two normals, without branches. With
  32-bit words one Philox block gives four normals instead of two. The price is a grid of 2^32 radii: E[Z^2] is too
  small by log(2) / 2^33 = 8.1e-11, and E[exp(sZ)] by a relative 2.0e-12 at s = 0.2, 1.1e-9 at s = 1 and 3.9e-7 at
  s = 2 (summed over the grid, not simulated). The relative sampling error of E[exp(sZ)] at 2^30 paths is 6e-6, 4e-5
  and 2e-4. The largest normal is 6.76.
- **Exponentials.** exp(+-x) = even(x^2) +- x odd(x^2) gives a path and its mirror image for the price of one, with no
  division. If no step can exceed 1/2, S_j is a running product and the range reduction falls away; otherwise
  the kernel sums the logarithms as before. The errors of the polynomials are stated in `native/vector_math.hpp`; all are
  below 1e-13.
- **Geometric leg.** It costs one multiply-add per fixing and one exponential per path, as in pass 1.
- **Unrolling.** Visual C++ 19.44 keeps a loop over five to eight coefficients as a loop.

Mistake worth knowing: the first AVX2 version subtracted 2^52 + 2^30 - 1/2, which is not a double. Every angle was off
by half a grid step (error of a normal up to 2e-9), invisible to any statistical test. The comparison with single
Philox blocks at a tolerance of 1e-12 found it.

Layout: one array per quantity over 64 paths, one pass per fixing, as in pass 1; the arrays stay in the first-level
cache. Philox already handles eight blocks at a time; it now takes about 3.2 of 10.6 cycles, the normals 5.4 and the
path 2.1 (IID, 52 fixings).

## The smoothed remainder (stage 3)

`native.smoothed_remainder` has the arguments and the values of `conditioning.smoothed_remainder`.

**Idea.** NumPy evaluates A(x) = mean of exp(alpha_j + beta_j x) over all fixings about ten times per path: three or four
Newton steps and six nodes. The band [low, top] is short, so the kernel makes one pass over the fixings, which gives the
Taylor polynomial of degree 10 of A at `top`; Newton's method and the quadrature then work on that polynomial. It is used
if r = beta_m (top - low) is at most 1/4 (error of order r^10 / 11! < 3e-14 of the value). Other paths take NumPy's way,
compiled. The derivation is in `native/smooth_kernel.hpp`. NumPy could use the same series.

**Gain, measured under load.** CPU cycles per path, 4096 paths, one thread, minimum of 25 interleaved repeats.
`direct` is NumPy's method compiled, so the two factors separate compiling from the series:

| Input | NumPy | direct | kernel | kernel without AVX2 | NumPy / direct | direct / kernel | NumPy / kernel |
|---|---:|---:|---:|---:|---:|---:|---:|
| GBM, 12 fixings | 5126 | 1104 | 402 | 1788 | 4.6 | 2.7 | 12.8 |
| GBM, 52 fixings | 30136 | 4076 | 1250 | 5789 | 7.4 | 3.3 | 24.1 |
| Heston, 12 fixings | 4759 | 1114 | 410 | 1781 | 4.3 | 2.7 | 11.6 |
| Heston, 120 fixings | 72586 | 9657 | 3512 | 13097 | 7.5 | 2.7 | 20.7 |

**Accuracy.** The aim was equality with NumPy to 1e-12 relative. The mean over 4096 paths agrees to that (tested).
Single paths differ by up to 7.3e-12 of their value, among paths above a thousandth of the mean. That is NumPy's
rounding: it computes A - 1 as a difference. Against 40-digit arithmetic on 72 paths each of three Heston cases (the
worst 12 and 60 random ones), the largest relative error is 1.1e-13 for the kernel and 4.2e-11 for NumPy. Neither matters
for a price; the point is that the disagreement is explained.

**What it took.** The first version was wrong by up to 9e-11 of the mean. The odd polynomial of the exponential had an
error of 5e-14, harmless for a price, but A - 1 is small and amplifies it. The odd polynomial now has one more term
(3.9e-17), the even one approximates (cosh x - 1) / x^2, and A(top) - 1 is summed as exp(l) - 1 - l with
l = log(S / K), whose sum is zero, so that no terms cancel. The plain estimators still take 0.51 to 0.56 of the time
of `v3` with these polynomials (under load, minima of 120 repeats).

| Tuning | Time relative to before: 12, 52, 120 fixings (under load) | Kept |
|---|---:|---|
| Two chains of powers of beta instead of one | 0.966, 0.953, 0.947 | yes |
| Newton started from the root of a parabola | 0.97, 0.99, 1.01 to 1.02 | yes, seen in two runs; a small gain for few fixings only |
| Tiles of 32 paths instead of 16 | 0.947, 0.924, 0.878 | yes |
| Tiles of 64 paths instead of 16 | 0.934, 0.902, 0.927 | no: not better than 32 at 120 fixings |
| Tiles of 8 paths | not better than 16 | no |

**An input NumPy cannot do.** With no variance left and log G = log K exactly, NumPy divides 0 by 0 and
raises ArithmeticError for the whole array. The kernel treats G as known and returns 0.

## The qe scheme for the Heston variance (stage 3b)

Once the remainder is compiled, the variance path is what a Heston price waits for. NumPy needs, per path with 12
fixings, 3797 cycles for the qe scheme with one step per fixing and 20384 with eight, against 390 for the compiled
remainder. `native.qe_moments` is the qe scheme of `heston_paths.return_moments` on one grid, driven by normals that the
caller supplies. They are read where they are, with any strides, so Sobol' points need no copy; `smoothed_remainder`
reads its normals the same way. The scheme `exact` stays in NumPy: it draws noncentral chi-square numbers.

Cycles per path and step, 4096 paths, 12 fixings, minima of 40 interleaved repeats (10 for NumPy and the scalar
backend), **under load**. The largest difference of a mean or a standard deviation from NumPy was 5.1e-14:

| Model | Steps per fixing | NumPy | scalar | AVX2 | NumPy / AVX2 |
|---|---:|---:|---:|---:|---:|
| default | 1 | 279.5 | 134.0 | 26.8 | 10.4 |
| default | 4 | 227.1 | 127.9 | 21.0 | 10.8 |
| B: v0 .0175, kappa 1.5768, theta .0398, xi .5751, rho -.5711 | 1 | 338.9 | 218.5 | 54.2 | 6.3 |
| B | 4 | 263.3 | 176.7 | 41.1 | 6.4 |
| C: v0 .04, kappa .5, theta .04, xi 1, rho -.9 | 1 | 368.3 | 265.4 | 50.6 | 7.3 |
| C | 4 | 286.3 | 240.8 | 46.0 | 6.2 |

In B and C many vectors mix paths of the two branches and must compute both.

Tried and without effect: tiles of 32, 64, 256 and 512 paths (all within 2% of 128, which was kept).

The whole integrand of `smooth_qmc.heston_remainder` with both parts compiled takes 2650 cycles per point instead of
10249 with one step per fixing, and 5035 instead of 19080 with four: 3.9 and 3.8 times faster (under load). What is left is
the matrix products and the reflection, which stay in NumPy.

`smooth_qmc` and `conditioning` still call NumPy: the package must work without the extension, and switching them is a
decision about their interface, not about the kernel.

# Pass 3

## Stage 1: Sceptical review of pass 2

Reviewed `native/smooth_kernel.hpp`, `qe_kernel.hpp`, `vector_math.hpp`, `philox.hpp`, `path_kernel.hpp`,
`kernel_avx2.cpp`, `kernel_scalar.cpp`, `engine.cpp`, `parallel.hpp`, `bindings.cpp` and `mcpricing/native.py`.

### Taylor truncation error & defects found and fixed

On `d in [-r / beta_m, 0]` (`r = 0.25`), because `S_j(top) > 0` and `0 < beta_j <= beta_m`, every term
`T_10(-u_j) - exp(-u_j)` satisfies `0 <= T_10(-u_j) - exp(-u_j) <= u_j^11 / 11!`, while
`A(top) - 1 = mean_j S_j(top) (1 - exp(-u_j)) >= mean_j S_j(top) u_j exp(-u_j)`. Term-by-term, the relative
truncation error at the root is bounded by `r^10 exp(r) / 11! <= 3.07e-14` for `r <= 0.25`, **provided** `P_10(d)`
actually has its root in `[-0.25 / beta_m, 0]`. Moreover, `T_10'(-u) >= exp(-0.25) - 0.25^10 / 10! > 0.778` and
`T_10''(-u) > exp(-0.25) > 0`, so `P_10` is strictly increasing and convex on `[-0.25 / beta_m, 0]` and has a root
there iff `P_10(-0.25 / beta_m) <= 0`.

| Defect | Consequence | Fix | Regression test |
|---|---|---|---|
| `SmoothKernel::live` ran 6 Newton steps on the even-degree polynomial `P_10(d)` before checking `abs(d * beta) <= 0.25` | On 10-year high-vol (`vol >= 1.5`), long intervals (`5x10y vol=1`), or paths with one huge fixing, `P_10(d)` bends up to `+inf` with no real root; Newton bounced into `[-0.25/beta, +0.25/beta]` (including positive `d`), giving >400% errors and negative remainders on both scalar and AVX2 | Check `taylor(c, -0.25 / beta) <= 0` *before* Newton (skipping 6 wasted iterations on wide bands) and clamp initial parabola guess to `[-0.25 / beta, 0]` | `test_taylor_switch_rejects_large_bands_and_spikes` |
| `Math::exp` clamped `x < -708` to `-708` and `x > 709` to `709`; `SmoothKernel::direct` multiplied `log(average) * average` before dividing by `a[1]` and checked `a[0] <= tol` | Underflowing `exp(-0.5 * x^2)` returned `3.3e-308` instead of `0`, producing spurious nonzero remainders (`1.7e-58` to `7.8e-25`) on spike paths; overflowing `log(average) * average` drove `low -> -inf`, making `a[0] = -1 <= tol` falsely converge and return `NaN` instead of raising `ArithmeticError` | Return `0` for `x <= -708.4` and `+inf` for `x >= 709.78` in `Math::exp`; compute `log(average) * (average / a[1])` and check `abs(a[0]) <= tol` in `direct` | `test_extreme_overflow_and_underflow_match_numpy` |
| `parallel_for` did not guard `std::vector<std::thread>` if `start(worker)` threw a non-`system_error` exception | Would call `std::terminate()` if a later thread creation threw `bad_alloc` | RAII `JoinGuard` joining started threads on unwind | Verified with existing `test_parallel_tasks` |

### Checks that passed

- **32-bit Box-Muller normal generator**: Because the `2^32` angle midpoints integrate every trigonometric polynomial
  `cos^p(theta)` (`p < 2^32`) exactly, odd moments are exact `0`; exact analytical summation over all `2^32` radii
  gives relative moment biases `-8.07e-11` (`p=2`), `-1.97e-9` (`p=4`), `-2.40e-8` (`p=6`), `-1.95e-7` (`p=8`).
  Exact discrete tail probabilities `P(Z > Phi^{-1}(1 - p))` have relative error `-2.6e-8` at `2^-16`, `-5.2e-7` at
  `2^-20`, `-1.1e-5` at `2^-24`, `-2.5e-4` at `2^-28`, `-7.4e-4` at `2^-30`, `-3.4e-3` at `2^-32`, and `-9.3e-3`
  at `2^-33` (`z = 6.338`, 8 discrete radii above `z`; max normal `6.7636`).
- **Neighbouring counters & empirical moments**: On 262,144 paths x 8 fixings (`SE = 2.0e-3`), max correlation across
  fixings was `2.10 SE`, lag-1 across adjacent paths `2.61 SE`, squared lag-1 `3.55 SE`, cross-stream `2.32 SE`,
  empirical moments 1..8 all within `1.67 SE`; AVX2 and scalar agree to `4.44e-16` across the `2^32` counter wrap.
- **Alignment, odd path counts, threads**: Tested `n` in `{0, 1, 2, 3, 4, 5, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129}`
  at unaligned slice offsets `0..3` doubles on `smoothed_remainder` and `qe_moments` (max AVX2 vs scalar diff `< 1e-13`),
  plus multi-thread exception propagation in both.

## Stage 2: Whole-price baseline profile

Recorded before any pass 3 optimization in `results/native-kernel-v3/profile-before.md` and `profile-before.json`
(via `benchmarks/profile_whole_price.py` under `quiet.ps1`). Dominant costs:
- **Heston `1e-3` (and ATM `1e-4`)**: `heston_known_part` takes 10–28 ms (70%–100% of price); `_heston_known` takes
  57–193 ms (79%–100% of Greeks, calling `half_line` 6 times).
- **GBM all targets & Heston `1e-5` (and OTM `1e-4`)**: `smoothed_remainder` / `remainder_derivatives` take 48%–94%
  of runtime, followed by Heston variance paths (30%–41% before compiling the remainder; ~80% after).

## Stage 3: Optimization log (one change at a time, interleaved A/B via `quiet.ps1`)

Every `heston_known_part` variant was checked against baseline on 500 random valid Heston parameter sets (limit
`1e-10 * spot`) and against 10 40-digit Decimal references (`moved <= 1e-38`).

| Attempt | Change | Accuracy (500 random / 10 40-digit) | Interleaved A/B timing (`quiet.ps1`, 21 repeats) | Kept | Notes |
|---|---|---|---|---|---|
| K1 | Sinh `scale` from `0.5 / sqrt(Var(log G))` (fixed `c = +-0.5`) | `4.20e-15` / `1.42e-16` | `B-100`: `1.03x`, `B-80`: **`0.78x`**, `C-100`: `1.05x`, `C-80`: **`0.72x`** | **No** | Enlarging `scale` while keeping `c = 0.5` maps the `z = 0` pole closer to the real `t` axis, shrinking the analyticity strip and increasing OTM points (`266 -> 396`, `585 -> 907`). |
| K2 | Gaussian saddle-point contour `c` backed off until `1.5 c` has finite moments | `1.33e-13` / `1.07e-16` | `B-100`: `0.98x`, `B-80`: **`0.87x`**, `C-100`: `1.01x`, `C-80`: **`0.91x`** | **No** | Heston's negative moment explosion (`c_- ~ -3.4` on C) blocks reaching the Gaussian saddle point, `exp(-i u k)` oscillation still forces the same halvings, and extra `_check_moments` calls add ~2 ms each. |
| K3 | Earlier halving stop via `moved^2 <= 1e-3 * tol * prev_moved` | **`1.25e-08`** / `1.35e-15` | `0.99x–1.04x` (within spread) | **No** | Failed `1e-10` accuracy on oscillatory case 297 (lucky cancellation at one halving fooled the ratio bound). |
| K1+K2 | Saddle contour + variance scale combined | **`1.64e-09`** / `1.07e-16` | `0.98x–1.07x` | **No** | Failed `1e-10` accuracy on case 23 and regressed `B-80`. |
| K5a | Compiled C++ `native/heston_known.hpp`: backward Riccati sharing `(beta, d, decay, E)` across rows `1..m` + `half_line` + multi-strike + single-pass `(val, d/du, d2/du2)` | `3.14e-15` / `1.70e-16` | `B-100`: `7.30 -> 0.687 ms` (**10.6x**), `B-80`: `13.37 -> 2.31 ms` (**5.8x**), `C-100`: `9.48 -> 1.41 ms` (**6.7x**), `C-80`: `22.84 -> 5.65 ms` (**4.0x**); Greeks: **4.3x–12.1x**; multi-strike `B(80+100)`: **1.28x** | **Yes** | Per-entry adaptive halving only on individual rows that need it; `kernel_avx2.cpp` stays untouched (1 external symbol). |
| K5b | Fast `cnorm`/`fast_cdiv` + unified `clog1p(0.5 c E)` (valid across both `short` and `inside` since `1 - g` and `1 - g e^{-d tau}` both lie in the open right half-plane) | `3.14e-15` / `1.70e-16` | `B-100`: `0.489 ms` (**14.9x** vs py), `B-80`: `1.92 ms` (**8.3x**), `C-100`: `1.08 ms` (**10.0x**), `C-80`: `3.89 ms` (**5.7x**); Greeks: **6.3x–15.7x** | **Yes** | Eliminated 3 `std::hypot` calls, 1 complex divide, 1 `log1p`, and 1 `atan2` per Riccati row. |
| K5c | Defer real-part `log(|1 + 0.5 c E|^2)` into a per-row product `prod_r` flushed once per row (keeping per-step `atan2` to preserve branch continuity) + hoisted `row_const` | `3.14e-15` / `1.70e-16` | `B-100`: `0.465 ms` (**15.3x**), `B-80`: `1.71 ms` (**8.8x**), `C-100`: `1.05 ms` (**10.2x**), `C-80`: `3.67 ms` (**6.0x**); Greeks: **6.7x–17.5x** | **Yes** | Clean gain beyond quartile spread across all four contracts. |
| G1 | Compiled AVX2+FMA `native/greeks_kernel.hpp` (`remainder_derivatives`): single fixing pass builds degree-10 Taylor polynomials `c[0..10]` (giving `excess`, `first = A - A'/s`, `second = A - 2A'/s + A''/s^2`, edge term) and `mv[0..10]`, `r <= 0.20`, Newton tol `1e-7` | mean rel `<= 2.8e-14` vs NumPy on all 4 rows | 4096 paths: `gbm12` `11.36 -> 0.746 ms` (**15.2x**), `gbm52` `80.56 -> 2.40 ms` (**33.6x**), `B` `9.97 -> 0.736 ms` (**13.5x**), `C` `9.98 -> 0.729 ms` (**13.7x**) | **Yes** | Caught two bugs during development: (1) Newton tol `1e-4` left `1e-10` linear error on Greeks (`1e-7` fixed it); (2) shifted `prev0/prev1` powers for `k >= 3` when `scale_loading != 0`, caught by `test_split_greeks.py`. |
| V1 | Pre-allocated in-place `exact` variance loop (`native.heston_block`) preserving exact `rng` draw order | `< 1e-14` vs `return_moments` | 4096-path Heston block with compiled remainder: `B-100` `6.84 -> 5.44 ms` (**1.26x**, 2.14x vs NumPy), `C-80` `6.23 -> 4.83 ms` (**1.29x**, 2.33x vs NumPy) | **Yes** | Removes ~1.4 ms/block of Python list/copy overhead while keeping `1e-14` pathwise parity with `backend="numpy"`. |
| V2 | Compiled `qe_moments` inside `heston_block` (same RNG order as NumPy `qe`) | `< 1e-12` vs NumPy `qe` | 4096-path block: `B-100` `2.04 ms` (**5.71x** vs `exact` NumPy, **2.67x** vs `exact_fast`), `C-80` `2.10 ms` (**5.35x** vs `exact` NumPy) | **Yes** | At 1 step/month `qe` bias is `< 1e-5` on `B-100`, `B-80`, `C-100` (`results/split-v1`). |
| N1 | Reusing contiguous `out=` buffer in `rng.standard_normal` on full blocks | bitwise identical | 4096 paths: 12f `0.397 -> 0.396 ms` (1.00x), 52f `1.966 -> 1.701 ms` (**1.16x**) | **Yes** (full blocks) | Native AVX2 Philox+Box-Muller normals are 3.06x (12f) to 3.49x (52f) faster (`0.130 ms`, `0.563 ms`), not swapped into `backend="native"` because Stage 4 requires `1e-10` pathwise parity with `backend="numpy"` for the same seed. |

## Stage 4 & Stage 5: Public wiring and whole-price gain

Added `backend="auto"` (`"numpy"` and `"native"` force one) to `conditioning.heston_known_part`,
`conditioning.smoothed_remainder`, `conditioning.price_heston_asian`, `split_greeks.remainder_derivatives`,
`split_greeks.price_with_greeks`, `smooth_qmc.gbm_remainder`, `smooth_qmc.heston_remainder` and
`smooth_qmc.price_asian_smooth_rqmc` (`conditioning.py` diff: +20/-7 lines). All 208 unit tests pass, including
`1e-10` parity tests and mocked no-compiler fallback tests. `native/check_isa.py` passes with 1 external symbol in
`kernel_avx2.obj`.

Whole-price gain of pass 3 (`results/native-kernel-v3/benchmark.json`, 15 interleaved repeats per measured budget).
Thirty cells were measured directly and 30 were extrapolated from 16,384 paths. Maximum price difference at the measured budgets was `1.07e-14`. The following summaries include projections.
- **All 60 cells**: geometric mean **5.85x** wall (**5.92x** CPU), range **2.01x to 14.96x**.
- **Prices (GBM + Heston `exact`, 18 cells)**: geometric mean **4.42x** wall (**4.40x** CPU).
- **Prices (GBM + Heston `qe`, 18 cells)**: geometric mean **6.81x** wall (**7.02x** CPU).
- **Greeks (GBM + Heston `exact`, 18 cells)**: geometric mean **5.95x** wall (**6.14x** CPU); with `qe`: **7.60x** wall (**7.47x** CPU).

Gain is far above the 3% series stop threshold. Remaining costs for any future pass: (1) compiled C++ noncentral
chi-square sampler for `scheme="exact"` (would need a separate RNG stream or opt-in flag if not tied to NumPy's
draw sequence), (2) compiled Philox normals in an opt-in native-stream smooth pricer (3.1x–3.5x faster normals on
GBM), and (3) AVX2 4-frequency complex Riccati in `heston_known.hpp` for deep-OTM Heston Greeks (`C-80` Greeks
currently spends 23 ms in 5 Fourier integrals).
