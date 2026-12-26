# Testing the One-Ratio Scaling Claim: $R = \sqrt{L} / \mathbb{E}[V \mid G = K]$

## 1. Setup and Claim Under Test

For any positive weights $w_1, \dots, w_m > 0$ ($\sum_{i=1}^m w_i = 1$) and jointly lognormal asset prices $S_i = e^{X_i}$ with $X \sim \mathcal{N}(\mu, \Sigma)$, define:
$$A = \sum_{i=1}^m w_i S_i, \qquad G = \prod_{i=1}^m S_i^{w_i} = e^Y, \qquad Y = \sum_{i=1}^m w_i X_i \sim \mathcal{N}(\mu_G, L),$$
$$L := \operatorname{Var}(\log G) = w^\top \Sigma w, \qquad V := \sum_{i=1}^m w_i (X_i - Y)^2, \qquad \bar{V}_K := \mathbb{E}[V \mid G = K], \qquad R := \frac{\sqrt{L}}{\bar{V}_K}.$$

**Claim under test:** As $R$ grows, the variance reductions (gains over crude Monte Carlo for the put $(K - A)^+$) of the geometric control variate, the $\{G < K\}$ split, and the smoothed split are of order $R^2$, $R^3$, and $R^4$ for any weighted average of lognormals.

**Verdict:** **True in the small-dispersion regime ($\bar{V}_K \to 0$ with $L$ bounded above, fixed moneyness $x_G$, positive loadings $\beta_i > 0$, and tight normalized shape of $V_K / \bar{V}_K$); FALSE as an unqualified statement "as $R$ grows".** Below we derive the exact leading-order formulas and give explicit counterexamples (analytical and numerical) where the powers or single-ratio dependence break down.

---

## 2. Independent Derivation

Write $Y = \mu_G + \sqrt{L}\,x$ ($x \sim \mathcal{N}(0, 1)$), $x_G = (\log K - \mu_G)/\sqrt{L}$, and $\Delta_i = X_i - Y$ (so $\sum_i w_i \Delta_i = 0$). Whenever $\max_i |\Delta_i| \ll 1$,
$$\frac{A - G}{G} = \sum_{i=1}^m w_i e^{\Delta_i} - 1 = \frac{1}{2} V + O(\|\Delta\|^3).$$
Let $V_K = V\big|_{x = x_G}$, define the dimensionless shape ratios $\gamma_3 := \mathbb{E}[V_K^3] / \bar{V}_K^3$ and $\gamma_4^{\mathrm{var}} := \operatorname{Var}(V_K^2) / \bar{V}_K^4$, and write the exact variance of the geometric put as $\operatorname{Var}((K - G)^+) = K^2 \Psi_{\mathrm{put}}(L, x_G)$, where $\Psi_{\mathrm{put}}(L, x_G) / L \to V_0(x_G) = \operatorname{Var}((x_G - x)^+)$ as $L \to 0$ and $\Psi_{\mathrm{put}}(L, 0) \to 1/4$ as $L \to \infty$.

1. **Crude MC:** $\operatorname{Var}((K - A)^+) \sim K^2 \Psi_{\mathrm{put}}(L, x_G)$.
2. **Geometric control variate:** On $\{G < K\}$, $(K - G)^+ - (K - A)^+ = \frac{1}{2} G V + O(G\|\Delta\|^3)$. Projecting orthogonally to $(K - G)^+$ leaves variance $\sim c_{\mathrm{CV}}(L, x_G, \text{law}(V/\bar{V}_K))\, K^2 \bar{V}_K^2$, giving:
   $$\mathrm{Gain}_{\mathrm{CV}} \sim \frac{\Psi_{\mathrm{put}}(L, x_G) / L}{c_{\mathrm{CV}}} \cdot R^2.$$
3. **Split estimator ($P_{\mathrm{known}} + (A - K)^+\mathbf{1}_{G < K}$):** Near $G = K$, the density of $G$ is $f_G(K) = \phi(x_G)/(K\sqrt{L})$. Provided the band width in $x$-units satisfies $\Delta x \approx V_K / (2\sqrt{L}) \ll \min(1, |x_G|^{-1})$ (narrow-band condition, requiring $R \gg \max(1, |x_G|)$), integrating $(D - y)^2$ over $y \in [0, D]$ with $D = \frac{1}{2} K V_K$ gives $\operatorname{Var}(Y_{\mathrm{split}}) \sim \frac{1}{3} f_G(K)\mathbb{E}[D^3] = \frac{\phi(x_G)}{24} K^2 \gamma_3 \bar{V}_K^3 / \sqrt{L}$, hence:
   $$\mathrm{Gain}_{\mathrm{split}} \sim \frac{24\,(\Psi_{\mathrm{put}}(L, x_G) / L)}{\phi(x_G)\,\gamma_3} \cdot R^3.$$
4. **Smoothed split ($P_{\mathrm{known}} + \mathbb{E}[(A - K)^+\mathbf{1}_{G < K} \mid Z_\perp]$):** Decomposing $X_i = \alpha_i(Z_\perp) + \beta_i x$ with $\beta_i = \operatorname{Cov}(X_i, Y)/\sqrt{L}$, if $\beta_i > 0$ for all $i$ then $A(x)$ is strictly increasing and convex, so $\{G < K < A\} = (x_A, x_G)$ is a single interval and $\mathbb{E}[(A - K)^+\mathbf{1}_{G < K} \mid Z_\perp] \sim \frac{1}{2} f_G(K) D^2 = \frac{\phi(x_G)}{8\sqrt{L}} K V_K^2$. Its variance is $\frac{\phi(x_G)^2}{64 L} K^2 \gamma_4^{\mathrm{var}} \bar{V}_K^4$, giving:
   $$\mathrm{Gain}_{\mathrm{smooth}} \sim \frac{64\,(\Psi_{\mathrm{put}}(L, x_G) / L)}{\phi(x_G)^2\,\gamma_4^{\mathrm{var}}} \cdot R^4.$$

Notice why this unifies **two** regimes:
- **Small volatility ($\sigma \to 0$, fixed correlation $\rho < 1$):** $\sqrt{L} \propto \sigma$, $\bar{V}_K \propto \sigma^2$, so $R \propto \sigma^{-1}$ and $\Psi_{\mathrm{put}}/L \to V_0(x_G)$ is constant, recovering $(\sigma^2 T)^{-1}, (\sigma^2 T)^{-3/2}, (\sigma^2 T)^{-2}$.
- **High correlation ($\rho \to 1^-$, fixed volatility $\sigma$):** $L = O(1)$ is fixed (so $\Psi_{\mathrm{put}}/L$ is constant), $\bar{V}_K \propto (1 - \rho) \to 0$, so $R \propto (1 - \rho)^{-1}$ and the gains scale as $R^2, R^3, R^4$.

---

## 3. Conditions Under Which the Claim Fails

Every factor in front of $R^2, R^3, R^4$ exposes a distinct failure mode:

1. **Growing $R$ via $L \to \infty$ instead of $\bar{V}_K \to 0$ (direct refutation of the unqualified claim):**
   Hold $\bar{V}_K > 0$ fixed and $x_G = 0$ ($K = e^{\mu_G}$) while sending $L \to \infty$ (e.g., two assets with $\sigma \to \infty$ and $\rho = 1 - 2\bar{V}_K/\sigma^2$). Then $R = \sqrt{L}/\bar{V}_K \to \infty$, but $\Psi_{\mathrm{put}}(L, 0)$ **saturates at $1/4$** instead of growing like $L$, while $\mathbb{E}[G^2\mathbf{1}_{G<K}] \sim K^2/(2\sqrt{2\pi L}) \propto R^{-1}$ and $f_G(K) \propto R^{-1}$. Consequently the three exponents **collapse from $(2, 3, 4)$ to $(1, 1, 2)$** (confirmed in Section 4, Counterexample A). The claim requires $L$ bounded above ($L = O(1)$) and $\bar{V}_K \to 0$.
2. **Forwards (or Itô drifts $-\frac{1}{2}\sigma_i^2 T$) differing by more than the noise:**
   Let $d_i = \mu_i - \mu_G$.
   - If $v_{\mathrm{det}} = \sum w_i d_i^2 \gtrsim \sqrt{L}$, then $R \lesssim 1$, the band $D \approx \frac{1}{2} K v_{\mathrm{det}}$ exceeds $K\sqrt{L}$, and both split and smoothed split can perform **worse than crude MC** (gain $< 1$; seen in Stage 6 at $r=0.20, T=5, \sigma=0.01$).
   - If $d_i \neq 0$ is fixed (e.g., $S_1 \neq S_2$, or unequal volatilities $\sigma_1 \neq \sigma_2$) while $\rho \to 1^-$, then $\bar{V}_K$ floors at $v_{\mathrm{det}} > 0$ so **$R$ saturates at a finite ceiling**, while $\operatorname{Var}(V_K) \to 0$ causes $\gamma_4^{\mathrm{var}} \to 0$ and $\mathrm{Gain}_{\mathrm{smooth}} \to \infty$ at finite $R$ (Counterexamples B and C).
3. **Assets negatively correlated with the geometric basket ($\beta_i = \operatorname{Cov}(X_i, Y)/\sqrt{L} < 0$):**
   Then $A(x; Z_\perp) = \sum w_i c_i e^{\beta_i x}$ is convex and U-shaped ($A(x) \to +\infty$ as $x \to \pm\infty$), not increasing. The band $\{x < x_G : A(x) > K\}$ is no longer a single interval $(x_A, x_G)$: it acquires a second left-tail piece $(-\infty, x_{\mathrm{left}})$ omitted by a single-root solver, and on paths with $\min_x A(x) > K$ no root exists at all (Counterexample D). Furthermore, by Cauchy–Schwarz, $\beta_i < 0 \implies \mathbb{E}[V] > w_i L \implies R < 1/(w_i\sqrt{L})$, so negative basket correlation can only coexist with $R \to \infty$ if $w_i \to 0$ or $L \to 0$.
4. **Degenerate or drifting shape ratios ($\gamma_3, \gamma_4^{\mathrm{var}}$ not $\Theta(1)$):**
   Even for exchangeable assets at fixed $\rho$, $V \propto \chi^2_{m-1}/m$ has $\gamma_4^{\mathrm{var}} = \frac{8}{m-1} + \frac{48}{(m-1)^2} + \dots \to 0$ as $m \to \infty$, so $\mathrm{Gain}_{\mathrm{smooth}}$ grows as $m R^4$ rather than $R^4$ alone (seen below: at $\rho = 0.99$, $m=10$ has smaller $R$ than $m=2$ yet $6.5\times$ larger smoothed gain).
5. **Extreme moneyness ($|x_G| \gtrsim R$ or $|x_G| \to \infty$):**
   The narrow-band condition requires $|x_G| \ll R$. For deep OTM puts ($x_G \to -\infty$), $\Psi_{\mathrm{put}}/(\phi(x_G) L) \sim |x_G|^{-3}$ shrinks the split gain while $f_G$ varies rapidly across the band; for deep ITM puts ($x_G \to +\infty$), $\phi(x_G)^{-1}$ makes split and smoothed gains grow exponentially faster than $R^3, R^4$.
6. **Non-small dispersion at tiny weights:** If $w_2 = \epsilon \to 0$ at fixed $\sigma, \rho < 1$, then $\bar{V}_K = O(\epsilon) \to 0$ ($R \propto \epsilon^{-1}$) even though $\Delta_2 = O(1)$ is not small; the $R^2, R^3, R^4$ powers survive via $e^{\Delta_2} - 1 - \Delta_2$, but the quadratic-form constants fail.

---

## 4. Numerical Verification (`benchmarks/verify_one_ratio.py`, `results/verify-references-v1/one_ratio.json`)

All Monte Carlo runs use 200,000 paths (150,000 for Counterexamples B/C) with independent Cholesky sampling and 12-point Gauss–Legendre smoothing.

### 4.1 Exchangeable Baskets ($m = 2$ and $m = 10$, $\sigma = 0.2$, $T = 1$, $S_i = K = 100$, $r = q = 0$, $\rho \to 1^-$)

| Basket | $\rho$ | $R$ | CV (sim / th) | Split (sim / th) | Smoothed (sim / th) |
|---|---:|---:|---:|---:|---:|
| $m = 2$ | 0.50 | 17.32 | 3.80e2 / 3.50e2 | 6.43e3 / 5.90e3 | 9.99e4 / 1.07e5 |
| | 0.90 | 97.47 | 1.12e4 / 1.12e4 | 1.23e6 / 1.02e6 | 1.05e8 / 1.04e8 |
| | 0.99 | 997.50 | 1.16e6 / 1.17e6 | 1.88e9 / 1.08e9 | 1.09e12 / 1.13e12 |
| **Slopes vs $R$** | | | **1.982** (th 2.002) | **3.103** (th 2.991) | **4.001** (th 3.992) |
| $m = 10$ | 0.50 | 8.24 | 3.75e2 / 3.49e2 | 5.73e3 / 5.63e3 | 3.66e5 / 3.75e5 |
| | 0.90 | 53.00 | 1.43e4 / 1.43e4 | 1.36e6 / 1.40e6 | 6.07e8 / 6.05e8 |
| | 0.99 | 553.05 | 1.57e6 / 1.56e6 | 1.14e9 / 1.57e9 | 7.11e12 / 7.10e12 |
| **Slopes vs $R$** | | | **1.985** (th 1.998) | **2.921** (th 2.983) | **3.992** (th 3.985) |

Both baskets confirm the exact $R^2, R^3, R^4$ power laws and theoretical cumulant constants to within a few percent (and $0.06\%$ at $7.1\times 10^{12}$ for $m = 10, \rho = 0.99$).

### 4.2 Counterexamples

- **Counterexample A ($L \to \infty$ at fixed $\bar{V}_K = 0.04$, $m = 2$, $x_G = 0$, $\sigma \in [0.6, 3.5]$, $R \in [14.1, 87.4]$):**
  Fitted log-log slopes across the full range drop to **`(1.48, 1.87, 2.80)`** — and on the upper pair $\sigma \in [2.4, 3.5]$ ($L \in [5.72, 12.21]$) drop further to **`(1.34, 1.30, 2.49)`**, converging toward the theoretical large-$L$ slopes **`(1, 1, 2)`**, directly refuting $(2, 3, 4)$ when $L$ is not bounded.
- **Counterexample B (Differing forwards $S = (100, 120)$, $\sigma = 0.2$, $\rho \in [0.5, 0.99]$):**
  $R$ saturates (`9.46 -> 23.44`) as $\bar{V}_K$ floors at $0.00831$, while $\gamma_4^{\mathrm{var}}$ collapses (`48.1 -> 0.44`) and smoothed gain jumps $3{,}925\times$ (`1.70e4 -> 6.67e7`, vs $R^4$ growing only $38\times$).
- **Counterexample C (Unequal volatilities $\sigma = (0.15, 0.35)$, equal spots, $\rho \in [0.5, 0.99]$):**
  Itô drift difference $\frac{1}{2}(\sigma_2^2 - \sigma_1^2) = 0.05$ caps $R$, while $\gamma_4^{\mathrm{var}}$ drops (`94.8 -> 13.4`) and smoothed gain surges $4.05\times 10^5\times$ (`1.14e5 -> 4.62e10`, vs $R^4$ growing $4.7\times 10^4\times$).
- **Counterexample D (Negative correlation with basket $w = (0.7, 0.3), \sigma = 0.2, \rho = -0.9$):**
  Loadings are $\beta = (+0.1913, -0.1468)$ ($\beta_2 < 0$). Out of 20,000 paths, $0.06\%$ have $\min_x A(x) > K$ (no root of $A(x) = K$ exists), and every path has a second U-shaped tail region $(-\infty, x_{\mathrm{left}})$ where $A(x) > K$.
