# Independent Check of Split and Smoothed-Split Greeks

The smoothed-split Greek formulas in `mcpricing/split_greeks.py` are algebraically exact (verified noise-free under Heston to `1e-12`–`1e-16` at ordinary correlations) and achieve `R^4` variance reduction on standard cases, but six-point quadrature fails as correlation approaches `±1`, the known-part vega bump can trigger moment explosion, and Case C gamma has extreme kurtosis.

## Failures, Biases, and Refuted Claims

- **Six-point Gauss–Legendre bias as `|rho| -> 1` (real bug, confirmed noise-free):** As `|rho|` nears `1`, conditional volatility shrinks like `sqrt(1 - rho^2)` while variance-driven spread stays fixed, stretching the integration interval to `8.1` normal standard deviations at `rho = -0.9999`. Six nodes miss the Gaussian peak: on 12 fixings, six vs 64 nodes differ by `0.17%` (remainder price), `2.24%` (delta), `1.85%` (gamma, single-path error `1,809`), and `1.79%` (vega). In a noise-free 2-fixing Heston quadrature test at `rho = -0.9999`, full-option gamma is off by `3.18%` (`7.02e-4`), delta by `1.02e-4`, vega by `4.56e-4`, and price by `3.49e-6`; switching only the six nodes to 64 cuts all four errors to `5.5e-16`–`4.8e-12` (`greeks_verification.json`).
- **Known-part vega bump crosses moment explosion:** `_heston_known` uses `bump = 0.02`. At `kappa = 0.5, theta = 0.04, xi = 1.2, rho = -0.2, T = 8.60` years (finite base moments; explosion at `8.73` years), the upward bump raises `ArithmeticError` (`greeks_verification.json`).
- **Refutation of "control vega gains more than `R` at the money" for fixed-vol baskets:** Small-vol GBM Asians reach `R^2` at the money (slope `2.17` vs `1.21` at `+1` std). On a fixed-vol 2-asset basket (`sigma = 0.2`, correlation to `1`), convexity drift keeps boundary vega nonzero at `K = S_0` (slope `1.72`) and median strike (`1.46`, falling to `1.19` on `rho` in `[0.95, 0.98]`), reaching `R^2` (`1.95`) only at `K* = 102.02` (`greeks_verification.json`).
- **Case C gamma heavy tails:** First-return likelihood-ratio gamma stays finite only because trapezoidal variance floors `s_1` (`max(1/s_1) = 56.2` at 1 step/month, `112.4` at 4; `2.2e13` at `v0 = 0`; `+2.6` SE bias at 1 step/month). Smoothed-split gamma stays finite even at `v0 = 0`, with kurtosis `1,200`–`6,585` (`greeks_verification.json`).
- **[WITHDRAWN] Earlier "time-stepping bias exposed in Heston delta":** Our first pass reported `z = +4.6` (Case B) and `+5.1` (Case C) at 1–4 steps/month and blamed variance discretization. That was wrong: our old reference delta was a `1e-3` spot finite difference of the recursion with truncation error `-1.0e-5` (Case B) and `-2.0e-5` (Case C). Against exact Fourier `deltas` and `gammas` in `heston_asian_reference.py`, all 36 Heston checks across Cases A, B, C (`steps = 1, 4, 16`) agree within `|z| <= 2.47` (`greeks_verification.json`).

## What Was Confirmed

| Check | Scope | Result |
|---|---|---|
| Noise-free Heston 2-fixing quadrature (`t = (0.5, 1.0)`) | `rho` in `{-0.7, +0.5, -0.99, -0.999, -0.9999}` | `rho = -0.7, +0.5, -0.99`: matches plain-payoff quadrature to `<= 1.8e-14` (P/D/G) and `<= 1.3e-11` (V); 64-pt GL holds to `4.8e-12` at `rho = -0.9999` |
| `remainder_derivatives` vs `brentq` + 64-pt GL FD | GBM std, 1d gap, 10y, 1% vol, `±5` std, zero var | Value `<= 6.5e-16`, `du <= 4.2e-7`, `d2u <= 1.6e-5`, vega `<= 5.9e-9`; zero-var finite |
| `price_with_greeks` vs exact references | 5 GBM stress cases + Heston A, B, C (`steps = 1, 4, 16`) | All 56 comparisons within `|z| <= 2.47` |
| Scaling orders in `R` (`m = 4` GBM Asian) | ATM & `+1` std | Control: D `1.17/1.07`, G `1.22/1.20`, V `2.17/1.21`; Smoothed: `4.13`–`4.50` |

## How It Was Run

Derivations: `docs/notes/verify-greeks.md` (before reading `split_greeks.py`). Checks: `benchmarks/verify_greeks.py` (Python 3.14, NumPy 2.5.4, SciPy 1.18.1), recorded in `greeks_verification.json`.
