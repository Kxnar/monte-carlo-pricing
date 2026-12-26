# Independent Check of Split and Smoothed-Split Greeks

The smoothed-split Greek formulas in `mcpricing/split_greeks.py` are algebraically exact and deliver the claimed `R^4` variance reduction on standard cases, but six-point quadrature breaks down as correlation approaches `±1`, the known-part vega bump can trigger moment explosion near the boundary, and Case C gamma has extreme kurtosis.

## Failures, Biases, and Refuted Claims

- **Six-point Gauss–Legendre bias as `|rho| -> 1` (real numerical bug):** When `|rho|` nears `1`, the conditional standard deviation shrinks like `sqrt(1 - rho^2)` while the variance-driven spread stays fixed, stretching the integration interval to `8.1` normal standard deviations at `rho = -0.9999`. Six nodes miss the narrow Gaussian peak, causing mean biases of `0.17%` (remainder price), `2.24%` (delta), `1.85%` (gamma, single-path error `1,809`), and `1.79%` (vega) relative to 64-point quadrature on the same formula (`greeks_verification.json`).
- **Known-part vega bump crosses moment explosion:** `_heston_known` uses a fixed `2%` relative volatility bump (`bump = 0.02`). At `kappa = 0.5, theta = 0.04, xi = 1.2, rho = -0.2, T = 8.60` years (finite base moments; explosion at `8.73` years), the upward bump explodes and raises `ArithmeticError` (`greeks_verification.json`).
- **Refutation of "geometric control vega gains more than `R` at the money" for fixed-volatility baskets:** For small-volatility GBM Asians, at-the-money control vega indeed scales as `R^2` (slope `2.17` vs `1.21` at `+1` standard deviation). For a fixed-volatility 2-asset basket (`sigma = 0.2`, correlation approaching `1`), the convexity drift keeps the boundary vega nonzero at both `K = S_0` (slope `1.72`) and the median strike (slope `1.46`, falling to `1.19` on `rho` from `0.95` to `0.98`). True `R^2` scaling (slope `1.95`) holds only at the exact shifted strike `K* = S_0 exp(+sigma^2 T / 2) = 102.02` (`greeks_verification.json`).
- **Case C gamma heavy tails and unbiasedness:**
  - *First-return likelihood-ratio gamma:* Only stays finite in Case C because trapezoidal integrated variance imposes an artificial floor on the first return's standard deviation (`max(1/s_1) = 56.2` at 1 step/month, `112.4` at 4 steps/month, growing as `sqrt(steps)`). At `v0 = 0`, `1/s_1` explodes to `2.2e13`. At 1 step/month, discretization bias is `+2.6` standard errors (`0.04148 ± 0.00094` vs `0.03906`).
  - *Smoothed-split gamma:* Avoids `1/s_1` and stays finite even at `v0 = 0`, but still has kurtosis `1,200`–`6,585` in Case C (`greeks_verification.json`), so small-sample error bars can be too narrow.
- **Time-stepping bias exposed in Heston delta:** Because smoothed-split delta has standard error `~3e-6`, trapezoidal variance discretization bias shows up at 1–4 steps/month in Cases B and C (`z = +4.6, +5.1`), shrinking toward zero at 16 steps/month (`z = +2.1, +3.2`).

## What Was Confirmed

| Check | Scope | Result |
|---|---|---|
| `remainder_derivatives` vs independent `brentq` + 64-pt GL finite differences | GBM standard, 1-day gap, 10y, 1% vol, `±5` std strikes, zero-variance path | Value `<= 6.5e-16`, `du <= 4.2e-7`, `d2u <= 1.6e-5`, vega `<= 5.9e-9`; zero-variance path finite |
| `_heston_known` stability | ATM, `±5` std strikes, `rho = ±0.99`, 1-day gap, 10y, 1% vol | Bump sensitivity `<= 8.6e-9` across all 8 non-exploding cases |
| `price_with_greeks` vs `convolution.py` (GBM) & `heston_asian_reference` (Case A) | 5 GBM stress cases + Heston Case A (4 quantities each) | All 24 comparisons within `|z| <= 2.03`; SE down to `7.5e-9` |
| Scaling orders in `R` (`m = 4` GBM Asian, `sigma` in `[0.05, 0.4]`) | ATM & `+1` std strike | Control slopes: D `1.17/1.07`, G `1.22/1.20`, V `2.17/1.21`; Smoothed slopes: `4.13`–`4.50` |

## How It Was Run

Derivations were written in `docs/notes/verify-greeks.md` before reading `mcpricing/split_greeks.py`. Numerical checks ran via `benchmarks/verify_greeks.py` (single process, Python 3.14, NumPy 2.5.4, SciPy 1.18.1), recording all outputs in `greeks_verification.json`.
