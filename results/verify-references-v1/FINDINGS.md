# Independent Verification of Deterministic References and Conditioning Claims

Every module was derived independently on paper before reading the implementation, then checked numerically against independent methods sharing no code. Supporting derivations are in `docs/notes/verify-*.md` and `docs/notes/one-ratio.md`; raw JSON outputs are in this folder.

## Defects, Refutations, and Operating Limits Found

1. **Already fixed on `study/error-vs-time` (merged into this branch):**
   - `heston._riccati` returned `NaN` via `0/0` when real $z$ hit coalescing Riccati roots ($d = 0$, e.g. $\kappa=1, \xi=0.5, \rho=0, a=(1+\sqrt{17})/2$); post-merge it returns the exact value `1.1740168607769277` (16 digits).
   - `convolution.py` lacked an upper cap on `step` for the $\pm i\pi$ branch points of $\log(1+e^u)$ (visible at $s = 1.581$ for $\rho \le 2$) and omitted `gamma` from `refinement`; both are now fixed.
2. **`heston_asian_reference.py` default `variance_max` truncates the variance tail when $2\kappa\theta/\xi^2 \gg 1$:**
   - Line 88 sets `variance_max = max(v0, theta) + 32*xi**2/(2*kappa)`, which is only $32/\sqrt{\text{feller}}$ stationary standard deviations above $\theta$. At `feller = 40` ($\kappa=4, \theta=0.04, \xi=0.0894$), default `variance_max = 0.072` errs by **`+0.00716`** (`4.046238` vs `4.039077`, `mass_err = 9.4e-5`) even at 128 variance nodes; at `feller = 100`, it errs by **`+0.974` (+24%)** (`5.014073` vs `4.039732`, `mass_err = 1.2e-2`). Supplying `variance_max = 0.15` restores `mass_err <= 5.6e-9`.
3. **`heston_asian_reference.py` fails on short (1-day) gaps and 252 daily fixings:**
   - 5 daily fixings (`default`): `P = -28.92` (`mass_err = 0.30`, true `0.72703`); refined `(1600, 96)` still errs by `-0.0022`.
   - 252 daily fixings: explodes to `-5.50e15` (`mass_err = 7.7e13`).
   - Uneven `[1/365, 1.0]`: default gives `-5.17` (`mass_err = 0.090`, true `3.1575`); refined `(1600, 96)` still errs by `-0.022`.
4. **`conditioning.predicted_gains` breaks down and can return negative gains under strong carry + low volatility:**
   - Fixed nonzero carry ($r = 0.05$) breaks the $(\sigma^2 T)^{-1}, ^{-3/2}, ^{-2}$ power laws (slopes drop to `-1.00, -1.27, -1.67` on $\sigma \in [0.05, 0.4]$), though `predicted_gains` still tracks degraded gains when $D \ll K\sigma_G$.
   - When deterministic drift dispersion exceeds $\sigma_G$ ($r = 0.20, T = 5, m = 12$, ATM), at $\sigma = 0.01$ both split and smoothed split lose to crude MC (`sim = 0.00, 0.28` vs `pred = 3.75, 92.4`), and at $\sigma = 0.005$ `predicted_gains` returns a **negative** split gain (`-0.29`).
5. **One-ratio claim ($R^2, R^3, R^4$ with $R = \sqrt{L}/\mathbb{E}[V \mid G = K]$) is refuted without extra hypotheses (`docs/notes/one-ratio.md`):**
   - Confirmed to 2+ digits on exchangeable baskets ($m = 2, 10$, $\sigma = 0.2$, $\rho \to 1^-$): empirical slopes `(1.98, 3.10, 4.00)` and `(1.99, 2.92, 3.99)`.
   - Refuted when $R$ grows via $L \to \infty$ at fixed $\bar{V}_K = 0.04$ (exponents drop toward `(1, 1, 2)`; measured `(1.34, 1.30, 2.49)` on $L \in [5.7, 12.2]$), when forwards or volatilities differ as $\rho \to 1^-$ ($R$ saturates while smoothed gain diverges), and when an asset has negative loading $\beta_i < 0$ on $\log G$ ($A(x)$ is U-shaped, $0.06\%$ of paths have no root at $w=(0.7, 0.3), \rho=-0.9$).
6. **Other operating limits:**
   - `heston_geometric_put` raises `ArithmeticError` at $v_0 = 0$ with extreme Feller violation and short maturity (`v0=0, feller=0.009, T=30/365`).
   - `convolution.py` runtime scales as $O(m(T/\Delta t_{\min}))$ on extreme uneven gaps (`uneven-1h-1y-m3`: `N = 8,456`, 2.6 s) and raises `OverflowError` if given an unvalidated fixing at $t_1 = 0$.

## What Was Confirmed (and to How Many Digits)

| Module / Target | Independent Method | Scope Tested | Confirmed Accuracy |
|---|---|---|---|
| `convolution.py` (Stages 1 & 2) | Večeř linear-ratio backward DP (cubic spline + GL/quad) | 26 cases (`asian_cases`, $\sigma\in[0.02,1]$, $T\in[1\text{w},5\text{y}]$, $m\in[1,252]$, uneven, far strikes, $r<0$, large $q$) | Price $10^{-15}$–$10^{-6}$ ($m\le 2$: 12–15 digits); $\Delta,\Gamma,\mathcal{V}$ to $10^{-6}$–$10^{-5}$; own refinement $\le 1.4\times 10^{-13}$ |
| `asian.py`, `portfolio.py` (Stage 3) | Direct `scipy.integrate.quad` (price, pathwise $\Delta,\mathcal{V}$) | All 26 Stage 2 cases | Price $\le 3.6\times 10^{-14}$, $\Delta \le 3.3\times 10^{-16}$, $\mathcal{V} \le 2.1\times 10^{-14}$ (14–16 digits) |
| `heston.py` (Stage 4) | Pole-free Riccati + `scipy.quad`, QuantLib, fine Euler MC | 23 cases (Feller $0.005$–$1.78$, $T\le 20\text{y}$, $\rho\ge -0.99$, $m\le 52$) | CF $\le 1.9\times 10^{-15}$ (no branch cuts); European vs QL $10^{-14}$–$10^{-13}$; Asian vs quad $10^{-14}$–$10^{-12}$ (QL Asian engine has $-4.74\times 10^{-9}\cdot\text{xiRightLimit}$ bias); MC $|z|\le 1.04$ |
| `conditioning.py` (Stage 6) | 2D GH (`gbm_known_part`), shifted-contour `quad` + Euler MC (`heston_known_part`), `brentq`+`ndtr` (`smoothed_remainder`), fresh GBM MC (`predicted_gains`) | 4 GBM, 14 Heston (neg/pos $\rho$, $T\le 10\text{y}$, near/past explosion), 9 smooth ($m=1,2,12$), 13 new `predicted_gains` cases + 4 vol sweeps | `gbm_known_part`: 14–15 digits; `heston_known_part`: 13–15 digits (`<=1.9e-13`), MC $|z|\le 0.38$, both past-explosion cases refused; `smoothed_remainder`: $0$ ($m=1$), $\le 2.3\times 10^{-14}$ (normal), $\le 1.2\times 10^{-9}$ ($\sigma=1, T=5$); `predicted_gains`: matches all 13 new cases across 10 decades |
| `heston_asian_reference.py` (Stage 5) | `_partial_transform` integrated vs `_riccati` and Euler MC; Cases A/B by independent Euler+CV MC; Case D conventions | Cases A–D + failure probes (`feller` $0.01$–$100$, $\rho\to -0.99$, daily, uneven) | Transform vs `_riccati`: $10^{-14}$ (A), $5\times 10^{-13}$ (B), $3\times 10^{-11}$ (C); transform vs MC $|z|\le 1.65$; Cases A & B confirmed to 3–4 decimals ($|z|\le 1.41$); `feller=0.01, 0.02` confirmed to 5+ digits |

**Case D vs Zeng & Kwok (2013) Table 4:** Alternative fixing-date conventions (121 dates incl. $t=0$, 120 dates $0\dots 119/12$, $10k/119$, midpoints) worsen the discrepancy from `0.015` to `0.11–0.28` across all strikes. Exact-scheme smoothed split confirms `heston_asian_reference.py` within $\le 1.5\sigma$ at all five strikes, ruling out the quoted Zeng & Kwok wing values (`K=60, 80, 140`) by $4$–$18\sigma$.
