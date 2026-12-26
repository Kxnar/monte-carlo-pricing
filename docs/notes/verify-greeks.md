# Independent Verification of Split and Smoothed-Split Greeks (`mcpricing/split_greeks.py`)

*(Section 1 was derived and written before reading `mcpricing/split_greeks.py` or section 5 of `docs/SPLIT_ESTIMATOR.md`. Section 2 records the code comparison and numerical checks, failures first.)*

---

## 1. Independent Paper Derivations (before reading code or docs)

### 1.1 Scaling Orders in $R = \sqrt{L} / \mathbb{E}[V \mid G = K]$ for Delta, Gamma, and Relative Vega

Let $L = \operatorname{Var}(\log G)$, $\sigma_G = \sqrt{L}$, $x_G = (\log K - \mu_G)/\sigma_G$, $V = \sum_{i=1}^m w_i (X_i - \log G)^2$, $\bar{V}_K = \mathbb{E}[V \mid G = K]$, and $R = \sqrt{L}/\bar{V}_K \gg 1$ (with $L$ bounded above, fixed $x_G$, equal forwards, and $\beta_i > 0$). Write $s_0 = \log S_0$ and $\lambda$ for a relative scaling of all volatilities ($\sigma \mapsto \lambda\sigma$; under Heston $(v_0, \theta, \xi) \mapsto (\lambda^2 v_0, \lambda^2\theta, \lambda\xi)$).

| Quantity | Crude Var | Geo CV (best $\beta^*$) | Split + LR weights | Smoothed split |
|---|---|---|---|---|
| Price | $\Theta(K^2 L)$ | $\Theta(R^2)$ | $\Theta(R^3)$ | $\Theta(R^4)$ |
| Delta ($S_0\Delta$) | $\Theta(K^2)$ | $\Theta(R)$ | $\Theta(R^3)$ (loses $L/s_1^2$) | $\Theta(R^4)$ ($\Theta(R^6)$ at exact $x_G=0$, exchangeable) |
| Gamma ($S_0^2\Gamma$) | $\Theta(K^2 / s_1^2)$ | $\Theta(R)$ | $\Theta(R^3)$ (loses extra $L/s_1^2$) | $\Theta(R^4)$ (gains $L/s_1^2$ over LR-PW crude) |
| Relative Vega ($\partial_\lambda P$) | $\Theta(K^2 L)$ | $\Theta(R)$ away from ATM; $\Theta(R^2)$ at small-$\sigma$ ATM (see caveat below!) | $\Theta(R^3)$ (loses factor $m$) | $\Theta(R^4)$ |

**Derivation of each entry and where it fails:**
1. **Delta ($D = -A\mathbf{1}_{A < K}$):**
   - Crude variance is $\Theta(K^2)$ from the jump at $A = K$.
   - Geometric CV difference $G\mathbf{1}_{G<K} - A\mathbf{1}_{A<K} = -(A-G)\mathbf{1}_{A<K} + G\mathbf{1}_{G<K<A}$ is dominated by the $O(K)$ indicator mismatch on the wedge $\{G < K < A\}$ of probability $\frac{\phi(x_G)}{2R}$, giving variance $\Theta(K^2 R^{-1})$ and gain **$\Theta(R)$** (the optimal $\beta^*$ removes only $O(R^{-2})$).
   - Unsmoothed split with LR weight $W_1 = Z_1/s_1$ has variance $\Theta(s_1^{-2}\cdot K^2\bar{V}_K^3/\sqrt{L}) = \Theta((L/s_1^2) K^2 R^{-3})$, so gain is **$\Theta(R^3 s_1^2 / L)$** (degrades by $1/m$ or $\Delta t_1/T$ when the first gap is short).
   - Smoothed split differentiates $h(s_0) \sim K\frac{\phi(x_G)}{2\sqrt{L}} V_K(s_0)^2$. Although the integral term and upper boundary term in $h'(s_0)$ are each $\Theta(K R^{-1})$, they cancel to leading order. Both remaining terms ($\partial_{s_0}\phi(x_G)$ and $\partial_{s_0} V_K$) are $\Theta(K R^{-2})$ because Cauchy–Schwarz bounds $|1 - \beta_i/\sqrt{L}| \le \sqrt{\bar{V}_K/(w_i L)}$, giving variance $\Theta(K^2 R^{-4})$ and gain **$\Theta(R^4)$**. (For an exchangeable basket with $\beta_i \equiv \sqrt{L}$ at exact $x_G = 0$, both $\Theta(K R^{-2})$ terms vanish and the gain rises to $\Theta(R^6)$.)
2. **Gamma ($S_0^2\Gamma = \mathbb{E}[-A\mathbf{1}_{A<K}(Z_1/s_1 - 1)]$):**
   - Crude LR-PW variance is $\Theta(K^2 / s_1^2)$.
   - Geometric CV mismatch is again $K(Z_1/s_1)\mathbf{1}_{G<K<A}$, giving variance $\Theta(K^2 R^{-1}/s_1^2)$ and gain **$\Theta(R)$**.
   - Unsmoothed split with second-order LR weight $W_{s_0,s_0} = (Z_1^2 - 1)/s_1^2 - Z_1/s_1$ has variance $\Theta(s_1^{-4} K^2 \bar{V}_K^3/\sqrt{L}) = \Theta((L/s_1^2) K^2 s_1^{-2} R^{-3})$, gain **$\Theta(R^3 s_1^2/L)$**.
   - Smoothed split differentiates $h(s_0)$ twice directly (no $1/s_1$ weight!), giving $\Theta(K R^{-2}/\sqrt{L})$ and variance $\Theta(K^2 R^{-4}/L)$ — gain **$\Theta(R^4 \cdot L/s_1^2)$** over LR-PW crude!
3. **Relative Vega ($\mathcal{V}_{\mathrm{rel}} = \partial_\lambda P|_{\lambda=1}$):**
   - Crude pathwise variance is $\Theta(K^2 L)$ since $\partial_\lambda A \approx K\sqrt{L}\,x$.
   - Geometric CV mismatch is $-(\partial_\lambda A - \partial_\lambda G)\mathbf{1}_{A<K} + (\partial_\lambda G)\mathbf{1}_{G<K<A}$. On $\{G < K < A\}$, $\partial_\lambda G \approx K(\sqrt{L}\,x_G - \sigma^2\bar{t})$.
     - Away from the money ($x_G \neq 0$): mismatch has variance $\Theta(K^2 L x_G^2 R^{-1})$, giving gain **$\Theta(R)$**.
     - **Subtlety / refutation of "more at the money" in fixed-vol baskets:** In the small-$\sigma$ limit ($\sigma \to 0$) at forward ATM ($K = S_0 e^{(r-q)\bar{t}}$), $\sqrt{L}\,x_G - \sigma^2\bar{t} = O(L) = O(\bar{V}_K)$, so the mismatch drops to $O(K^2 L R^{-3})$ and the $-K V \mathbf{1}_{x < 0}$ term dominates, giving gain **$\Theta(R^2)$**. **However**, for a **fixed-volatility basket** ($L = O(1)$ as $\rho \to 1^-$), at $K = S_0$ or $x_G = 0$, $\partial_\lambda G|_{G=K} = -\frac{1}{2} K\sigma^2 T$ (or $-K\sigma^2 T$) is a *nonzero $O(1)$ constant*, so the gain stays **$\Theta(R)$** unless $K$ is placed at the exact zero-crossing $K^* = S_0 e^{(r-q)\bar{t} + \frac{1}{2}\sigma^2\bar{t}}$!
   - Unsmoothed split with LR weight $W_\lambda = \sum_k(Z_k^2 - 1 - s_k Z_k)$ ($\operatorname{Var} = \Theta(m)$) has variance $\Theta(m K^2 \bar{V}_K^3/\sqrt{L}) = \Theta(m K^2 L R^{-3})$, gain **$\Theta(R^3/m)$**.
   - Smoothed split scales $V_K(\lambda) = \lambda^2 V_K$, $\sqrt{L(\lambda)} = \lambda\sqrt{L}$, and $\partial_\lambda x_G = O(1)$, so $\partial_\lambda h = \Theta(K\sqrt{L}\,R^{-2})$ and gain is **$\Theta(R^4)$**.
4. **Failure conditions:** Every order fails under the one-ratio failure modes ($L \to \infty$ at fixed $\bar{V}_K$, forwards differing by more than noise, negative basket correlation $\beta_i < 0$, extreme strikes $|x_G| \gtrsim R$, degenerate $\gamma_4^{\mathrm{var}} \to 0$). In addition, smoothed Delta and Gamma break when $s \to 0$ (zero-variance path, $1/s$ and $1/s^2$ diverge) or when $|x_G|$ triggers an unsmoothed fallback; LR-PW Gamma can suffer heavy tails / infinite variance if $1/s_1$ has a power-law tail near zero variance (Feller $\ll 1$).

### 1.2 Exact First and Second Derivatives of the Smoothed Remainder in $\log S_0$ and Relative Volatility Derivative Under Heston

With $\log(S_j/K) = \alpha_j + \beta_j x$, $\log(G/K) = M + s x$, $A(x) = \frac{K}{m}\sum_{j=1}^m e^{\alpha_j + \beta_j x}$, $x_G = -M/s$, $A(x_A) = K$, $\bar{\beta}_A = A_x(x_A)/K$, and $h(s_0) = \int_{x_A}^{x_G} (A(x) - K)\phi(x)\,dx$:

1. **First derivative in $s_0 = \log S_0$** (since $\partial_{s_0} A = A$, $x_G' = -1/s$, and $A(x_A) - K = 0$ kills the lower boundary term):
   $$h'(s_0) = \int_{x_A}^{x_G} A(x)\,\phi(x)\,dx - \frac{A(x_G) - K}{s}\,\phi(x_G).$$
   (Put remainder delta is $e^{-rT} h'(s_0)/S_0$.)

2. **Second derivative in $s_0 = \log S_0$** (now the lower boundary term $-A(x_A)\phi(x_A) x_A' = +\frac{K}{\bar{\beta}_A}\phi(x_A)$ is nonzero since $x_A' = -1/\bar{\beta}_A$, and $\frac{d}{ds_0} A(x_G) = A(x_G) - A_x(x_G)/s$, $\frac{d}{ds_0}\phi(x_G) = \frac{x_G}{s}\phi(x_G)$):
   $$h''(s_0) = \int_{x_A}^{x_G} A(x)\,\phi(x)\,dx + \frac{K}{\bar{\beta}_A}\,\phi(x_A) + \frac{A_x(x_G) - 2 s A(x_G) - x_G(A(x_G) - K)}{s^2}\,\phi(x_G).$$
   Subtracting $h'(s_0)$ cancels the integral completely, leaving pure boundary terms for $S_0^2 \Gamma_{\mathrm{rem}}$:
   $$S_0^2\frac{\partial^2 h}{\partial S_0^2} = h''(s_0) - h'(s_0) = \frac{K}{\bar{\beta}_A}\,\phi(x_A) + \frac{A_x(x_G) - s(A(x_G) + K) - x_G(A(x_G) - K)}{s^2}\,\phi(x_G).$$
   (Check at $m = 1$: $x_A = x_G$, $A(x_G) = K$, $A_x(x_G) = s K$, $\bar{\beta}_A = s$, giving $h' = h'' = 0$ identically.)

3. **Relative volatility-level derivative under Heston** ($\lambda$-scaling $(v_0, \theta, \xi) \mapsto (\lambda^2 v_0, \lambda^2 \theta, \lambda\xi)$):
   The variance path scales deterministically as $\tilde{v}_t = \lambda^2 v_t$ and $\tilde{I}_k = \lambda^2 I_k$ (preserving the Feller ratio). On interval $k$:
   $$\mu_k(\lambda) = (r - q)\Delta_k + \lambda\,\mu_k^{(1)} - \frac{1}{2}\lambda^2 I_k, \qquad s_k(\lambda) = \lambda s_k,$$
   where $I_k = s_k^2 / (1 - \rho^2)$ (note: reconstructing $I_k$ from $s_k^2/(1-\rho^2)$ breaks as $\rho \to \pm 1$, so $I_k$ should be supplied directly!). Hence at $\lambda = 1$:
   $$\mu_k' = \mu_k - (r - q)\Delta_k - \frac{1}{2} I_k, \qquad s_k' = s_k, \qquad u_k' = 0, \qquad \beta_j' = \beta_j,$$
   $$\alpha_j' = \sum_{k \le j}(\mu_k' + s_k Z_{\perp, k}) = \alpha_j - \log(S_0/K) - (r - q) t_j - \frac{1}{2}\sum_{k \le j} I_k, \qquad M' = \sum_{k=1}^m w_k \mu_k', \qquad x_G' = -\frac{M'}{s} - x_G.$$
   Therefore, since the lower boundary term vanishes ($A(x_A) = K$):
   $$\frac{\partial h}{\partial \lambda}\Big|_{\lambda=1} = \int_{x_A}^{x_G}\!\left(\frac{K}{m}\sum_{j=1}^m (\alpha_j' + \beta_j x)\,e^{\alpha_j + \beta_j x}\right)\phi(x)\,dx - \big(A(x_G) - K\big)\phi(x_G)\!\left(\frac{M'}{s} + x_G\right).$$

---

## 2. Code Audit and Stress Verification — Failures First

(`benchmarks/verify_greeks.py`, `results/verify-greeks-v1/greeks_verification.json`)

### 2.1 Failures, Biases, and Refuted Claims

1. **6-point Gauss–Legendre breaks as $|\rho| \to 1$ (real bias in `remainder_derivatives` and `smoothed_remainder`):**
   When $|\rho|$ approaches $1$, the conditional standard deviation $s \propto \sqrt{1 - \rho^2}$ shrinks while the variance-driven spread $V$ stays $O(1)$, stretching the integration interval `top - low` far past $1$. At $\rho = -0.9999$ (Case A parameters, 200 paths), `top - low` reaches **`8.10`** standard normal units (90th percentile `2.46`). Six Gauss–Legendre nodes miss the narrow $e^{-x^2/2}$ peak inside a width-8 interval: comparing 6-point vs 64-point Gauss–Legendre on the exact same formula gives systematic mean biases of **`0.17%`** (remainder price), **`2.24%`** (remainder $\partial_u$), **`1.85%`** (remainder $\partial_u^2$, single-path error `1,809`), and **`1.79%`** (remainder vega). At $\rho = \pm 0.999$, single-path errors already reach `2.0e-4` ($\partial_u$) and `8.8e-2` ($\partial_u^2$).
2. **`_heston_known` vega bump (`bump = 0.02`) triggers moment explosion on valid contracts near the explosion boundary:**
   At $\kappa = 0.5, \theta = 0.04, \xi = 1.2, \rho = -0.2, T = 8.60$ yr ($T^*(1.5) = 8.726$ yr, so the base model's moments are finite), scaling $\xi$ by $e^{+0.02}$ crosses the explosion boundary and raises `ArithmeticError`. At $5\sigma$ ITM (`heston-caseA-p5sd`), `bump = 0.02` vs `bump = 0.002` gives a `2.1e-4` relative difference in known-part vega (absolute `1.6e-11`, harmless because vega itself is $\sim 10^{-7}$).
3. **Refutation of "CV vega gains more than $R$ at the money" for fixed-volatility baskets:**
   For small-$\sigma$ GBM Asians, ATM CV vega indeed scales as $R^2$ (`slope = 2.17` vs `1.21` at $+1\sigma$). However, for a **fixed-volatility** 2-asset basket ($\sigma = 0.2$, $\rho \to 1^-$), the Itô drift $-\sigma^2\bar{t}$ keeps $\partial_\lambda G|_{G=K} \neq 0$ at both $K = S_0$ (`slope = 1.72`) and $K = \text{median}(G)$ ($x_G = 0$, `slope = 1.46`, dropping to `1.19` on $\rho \in [0.95, 0.98]$). True $R^2$ scaling (`slope = 1.95`) occurs only at the exact zero-crossing $K^* = S_0 e^{(r-q)\bar{t} + \frac{1}{2}\sigma^2\bar{t}} = 102.02$.
4. **Heavy tails and scheme-dependent unbiasedness of Gamma in Case C ($2\kappa\theta/\xi^2 = 0.04, \rho = -0.9$):**
   - **LR-PW Gamma ($Z_1 / s_1$):** In `heston_paths.py`, the trapezoidal integrated variance $I_1 \ge \frac{\Delta t_1}{2\cdot\text{steps}} v_0$ creates an artificial positive floor on $s_1$ when $v_0 > 0$: `max(1/s_1)` equals **`56.2`** (`steps=1`) and **`112.4`** (`steps=4`) for both `exact` and `qe` (exact theoretical floor $\propto \sqrt{\text{steps}/v_0}$), and `39.7` / `79.5` for `euler`. At `steps = 1`, LR-PW Gamma shows discretization bias (`0.04148 ± 0.00094` vs `0.03906`, $+2.6\sigma$). If $v_0 = 0$ (permitted by `Heston`), `min(s_1)` collapses to **`4.55e-14`** (`max(1/s_1) = 2.2e13`) because $\mathbb{E}[I_1^{-1/2}] = \infty$ when $2\kappa\theta/\xi^2 < 1/2$, breaking LR-PW Gamma completely.
   - **Smoothed split Gamma (`split_greeks.py`):** Avoids $1/s_1$ and remains finite even at $v_0 = 0$ (`mean = 2.2e-5 ± 5e-6`), because it uses $s$ of the full 12-month $\log G$. However, its remainder Gamma still has **kurtosis `1,200`–`6,585`** in Case C (`exact`/`qe`/`euler`, `steps=1, 4`), so small-sample standard errors can understate true uncertainty.
5. **[WITHDRAWN] Earlier "time-stepping bias exposed in Heston delta" finding:**
   Our first pass reported `z = +3.81, +4.55` (Case B) and `z = +6.16, +5.07` (Case C) for smoothed-split delta at `steps = 1, 4` and attributed this to trapezoidal variance time-stepping bias. **That conclusion was wrong and is withdrawn.** Our earlier reference delta was a spot finite difference (`eps = 1e-3`) of `heston_asian_put_references`, whose own truncation error was **`-9.99e-6`** in Case B and **`-2.04e-5`** in Case C (vs estimator SE `~3e-6`). Rerunning against the exact Fourier `HestonAsianReference.deltas` and `gammas` (`c40f9a6`) removes the discrepancy completely: Case A gives `z_D = -1.41, -0.91, +0.57` and `z_G = +0.35, -1.38, +0.14`; Case B gives `z_D = +0.71, +1.13, -1.44` and `z_G = -1.35, +0.80, -1.79`; Case C gives `z_D = +1.25, -0.89, -2.47` and `z_G = +2.24, -1.24, -1.05` across `steps = 1, 4, 16`.

### 2.2 Code Audit, Noise-Free Heston Quadrature, and Confirmed Results

- **Noise-free Heston 2-fixing quadrature test (exact CIR transitions + trapezoidal integrated variance, `t = (0.5, 1.0)`, `K = 100`, Case A parameters across $\rho$):**
  Using 36-node Gauss–Jacobi quadrature on each non-central $\chi^2$ transition ($v_0 \to v_1 \to v_2$, total mass error `8.9e-15`) and 32-node Gauss–Hermite quadrature on the orthogonal normal $Z_\perp$, we compare `known_scheme + remainder_derivatives` directly against an independent Black-formula + Gauss–Hermite integration of the plain payoff over the exact same discrete-scheme law (exact analytical spot derivatives, 4th-order `h = 1e-4` vega):
  - At $\rho = -0.7$: abs diff `[8.9e-16, 5.6e-17, 3.5e-18, 8.2e-12]` (price, delta, gamma, vega).
  - At $\rho = +0.5$: abs diff `[2.7e-15, 1.1e-16, 0.0, 1.3e-11]`.
  - At $\rho = -0.99$: abs diff `[3.6e-15, 4.8e-15, 1.8e-14, 2.2e-12]`.
  - At $\rho = -0.999$: 6-node GL begins to drift (`[8.5e-12, 3.5e-10, 1.9e-9, 2.4e-9]`), while 64-node GL holds `[8.9e-16, 2.2e-16, 1.7e-16, 5.7e-12]`.
  - At $\rho = -0.9999$: 6-node GL gives a **`3.18%`** error on full-option gamma (`7.02e-4`), `1.02e-4` on delta, `4.56e-4` on vega, and `3.49e-6` on price; replacing only the 6 nodes with 64-node GL drops all four to **`[1.8e-15, 5.6e-17, 5.5e-16, 4.8e-12]`**. This confirms both the exact unbiasedness of the Heston estimator for the discrete scheme and that the $|\rho| \to 1$ bias comes solely from the 6-node rule.

- **Formula equivalence:** `split_greeks.py` works in $y = \log(G/K)$ so the upper edge $y = 0$ is fixed and the $O(K R^{-1})$ cancellation happens analytically inside the integral. Integration by parts confirms row 1 (`first + excess*x/s`), row 2 (including the lower boundary term `(stocks*c).mean()**2 / (stocks*beta).mean() * phi(x_A)`), and row 3 (Heston relative volatility-level derivative via `scale_moments`) are algebraically identical to Section 1.2, and better conditioned numerically.
- **Zero-variance path (`sds = 0`):** Handled cleanly via the `dead` branch (finite, no `NaN`/division by zero; as documented, ignores the boundary jump at $G = K$).
- **Path-by-path `remainder_derivatives` vs independent `brentq`+64-pt GL FD:** Matches across GBM standard, 2 fixings 1 day apart, 10 years, 1% volatility, and $\pm 5\sigma$ strikes (`val <= 6.5e-16`, `du <= 4.2e-7`, `d2u <= 1.6e-5`, `dvol <= 5.9e-9`, limited by the $10^{-4}$ FD step).
- **`_heston_known`:** Clean across ATM, $\pm 5\sigma$ strikes, $\rho = \pm 0.99$, 2 fixings 1 day apart, 10 years, and 1% volatility (`|dVega_bump| <= 8.6e-9`).
- **Full `price_with_greeks` vs `convolution.py` (GBM, 5 cases) and exact Fourier `HestonAsianReference` (Cases A, B, C, `steps = 1, 4, 16`):** All 20 GBM comparisons agree within `|z| <= 2.03` (SE down to `7.5e-9`), and all 36 Heston comparisons across Cases A, B, and C agree within `|z| <= 2.47` (no systematic delta bias once exact Fourier references replace FD).
- **Scaling orders in $R$ (`asian-m4`, $\sigma \in [0.05, 0.4]$):**
  - ATM: Geo CV slopes `(D: 1.17, G: 1.22, V: 2.17)`, Smoothed Split slopes `(D: 4.16, G: 4.50, V: 4.23)`.
  - $+1\sigma$: Geo CV slopes `(D: 1.07, G: 1.20, V: 1.21)`, Smoothed Split slopes `(D: 4.21, G: 4.13, V: 4.19)`.
  Confirms CV $R$ for delta/gamma (and OTM vega), $R^2$ for small-$\sigma$ ATM vega, and $R^4$ for smoothed split on all four.
