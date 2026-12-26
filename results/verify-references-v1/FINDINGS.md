# Independent Check of Deterministic Reference Pricers

All five reference modules are mathematically sound on their intended grids, and four real bugs found by this audit were fixed on `study/error-vs-time`, leaving known limits at positive correlation with high volatility-of-volatility, daily fixings, and strong drift.

## What Was Found Wrong (and Current Status)

- **Variance cut-off too narrow at low volatility-of-volatility (`heston_asian_reference.py`, FIXED in `5eb6ec4`):** The original default upper bound covered only the exponential tail, not the spread of the variance. At Feller ratio 40 the price erred by `+0.0072` (`stage5_heston_asian.json`), and at 100 by `+0.974` (+24%). The new non-central chi-square bound fixes both to `3e-12` (`stage5_fix_check.json`).
- **Short gaps and daily fixings returned nonsense (`heston_asian_reference.py`, FIXED to refuse in `5eb6ec4`):** Five daily fixings returned `-28.92` (true `0.7270`), uneven 1-day-plus-1-year returned `-5.17` (true `3.1575`), and 252 daily fixings blew up to `-5.5e15` (`stage5_heston_asian.json`). All three now raise `ArithmeticError` once mass or forward error exceeds `1e-7` (`stage5_fix_check.json`).
- **Still open — positive correlation with high volatility-of-volatility (`heston_asian_reference.py`):** Under the stock-weighted forward measure, mean reversion drops from `kappa` to `kappa - rho * xi`. At `rho = +0.8, kappa = 1, xi = 0.9` or `1.5`, the pricing-measure bound misses the forward by `3.9e-6` to `3.8e-4` and raises; the refusal message omits `variance_max` and `half_range` (`stage5_fix_check.json`). High initial variance (`v0 = 1.0`) also requires widening `half_range` beyond `3.0`.
- **Equal Riccati roots gave `NaN` (`heston.py`, FIXED):** Real arguments hitting zero discriminant divided `0/0` (`stage4_heston.json`); post-merge the same point matches to 16 digits (`1.1740168607769277`).
- **Branch-point step cap and gamma refinement (`convolution.py`, FIXED):** Both are fixed on `study/error-vs-time`. Remaining limits: `O(m T / dt_min)` runtime on extreme uneven gaps (`1 hour + 1 year`: 8,456 nodes, 2.6 s) and `OverflowError` on an unvalidated time-zero fixing (`stage2_convolution.json`).
- **Gain formula broke under strong drift (`scaling.py`, FIXED to refuse in `5eb6ec4`):** At 20% rate, 5 years, and 0.5% vol, `predicted_gains` returned `-0.29` for the split; it now raises `ValueError` when the deterministic gap exceeds the common noise (`stage5_fix_check.json`).
- **One-ratio law refuted without extra conditions (`one_ratio.json`):** The `R^2, R^3, R^4` powers hold on equal-asset baskets as correlation approaches 1 (slopes `1.98, 3.10, 4.00` for 2 assets; `1.99, 2.92, 3.99` for 10), but fail when `R` grows via large variance (slopes drop toward `1, 1, 2`), when forwards or vols differ, or when an asset correlates negatively with the basket.

## What Was Confirmed

| Module | Independent Check | Agreement | File |
|---|---|---|---|
| `convolution.py` | Večeř backward DP (26 cases) | Price `1e-15`–`1e-6`; Greeks `<= 1.3e-5` | `stage2_convolution.json` |
| `asian.py`, `portfolio.py` | Direct `scipy.quad` (26 cases) | Price/Delta/Vega `<= 3.6e-14` | `stage3_geometric_asian.json` |
| `heston.py` | Pole-free Riccati + `quad`, QuantLib, MC (23 cases) | CF `<= 1.9e-15`; price `<= 3.3e-11`; MC `|z|<=1.04` | `stage4_heston.json` |
| `conditioning.py` | 2D GH, shifted `quad`, `brentq`, MC | Known `<= 1.9e-13`; smooth `<= 1.2e-9` | `stage6_conditioning.json` |
| `heston_asian_reference.py` | Transform vs `_riccati` & MC; Euler+CV MC on A, B | Transform `<= 3.4e-11`; A, B `|z|<=1.41` | `stage5_heston_asian.json` |

**Case D vs Zeng and Kwok (2013):** Five alternative date conventions (including 121 dates with `t = 0`) worsen the `0.015` gap to `0.11`–`0.28`; exact-scheme smoothed split confirms `heston_asian_reference.py` within `1.5` standard errors across all strikes (`stage5_heston_asian.json`).

## How It Was Run

Every formula was derived independently before reading the code, then tested via `benchmarks/verify_*.py` (Python 3.14, NumPy 2.5.4, SciPy 1.18.1, QuantLib 1.43, single process). Full unit tests: 163/163 pass.
