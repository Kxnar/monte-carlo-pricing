# Independent Verification of `mcpricing/conditioning.py`, `mcpricing/theory.py`, and `docs/SPLIT_ESTIMATOR.md`

## 1. Independent Derivations (written before reading the implementation or docs)

### 1.1 Split of the Arithmetic Asian Put on $\{G < K\}$
For any positive asset path with $A = \frac{1}{m}\sum_{k=1}^m S_{t_k}$ and $G = (\prod_{k=1}^m S_{t_k})^{1/m}$, AM–GM gives $A \ge G$ pointwise, hence $\{A < K\} \subseteq \{G < K\}$. On $\{G \ge K\}$, $(K - A)^+ = 0$; on $\{G < K\}$, $(K - A)^+ = (K - A) + (A - K)^+$. Therefore, pointwise under any positive price model:
$$(K - A)^+ = (K - A)\mathbf{1}_{G < K} + (A - K)^+\mathbf{1}_{G < K}.$$
Taking discounted risk-neutral expectation gives
$$P_A = \underbrace{e^{-rT}\mathbb{E}\!\left[(K - A)\mathbf{1}_{G < K}\right]}_{P_{\text{known}} \text{ (Curran lower bound)}} + \underbrace{e^{-rT}\mathbb{E}\!\left[(A - K)^+\mathbf{1}_{G < K}\right]}_{R \ge 0}.$$
The residual $(A - K)^+\mathbf{1}_{G < K}$ is supported solely on the thin wedge $\{G < K < A\}$, where $0 < A - K < A - G$.

### 1.2 Known Part Under GBM
With $X_k = \log(S_{t_k}/S_0) \sim \mathcal{N}(\mu_k, \sigma^2 t_k)$, $\mu_k = (r - q - \frac{1}{2}\sigma^2)t_k$, and $Y = \log(G/S_0) = \frac{1}{m}\sum_{j=1}^m X_j \sim \mathcal{N}(\mu_G, \sigma_G^2)$:
$$\mu_G = (r - q - \tfrac{1}{2}\sigma^2)\bar{t}, \quad \sigma_G^2 = \frac{\sigma^2}{m^2}\sum_{j,k=1}^m \min(t_j, t_k), \quad c_k = \operatorname{Cov}(X_k, Y) = \frac{\sigma^2}{m}\sum_{j=1}^m \min(t_k, t_j).$$
Let $k_0 = \log(K/S_0)$ and $x_G = (k_0 - \mu_G)/\sigma_G$. Under the exponentially tilted measure $d\mathbb{Q}_k/d\mathbb{Q} = S_{t_k}/\mathbb{E}[S_{t_k}]$, $Y$ shifts by $+c_k$, giving:
$$P_{\text{known}}^{\text{GBM}} = e^{-rT}\!\left[K\,\Phi(x_G) - \frac{S_0}{m}\sum_{k=1}^m e^{(r-q)t_k}\,\Phi\!\left(x_G - \frac{c_k}{\sigma_G}\right)\right].$$

### 1.3 Known Part Under Heston: Contour Integral, Pole Sign, Moment Condition, and Explosion Time
Define the affine transforms $\Psi_0(z) = \mathbb{E}[(G/S_0)^z]$ and $\Psi_k(z) = \mathbb{E}[(S_{t_k}/S_0)(G/S_0)^z]$ ($k = 1, \dots, m$). Since $\log(S_{t_k}/S_0) + z\log(G/S_0) = \sum_{j=1}^m a_{k,j}\Delta X_j$ with $a_{k,j} = \mathbf{1}_{j \le k} + z\frac{m-j+1}{m}$, each $\Psi_k(z)$ is evaluated by the same backward Riccati recursion as `heston.py`. Let $\Psi_A(z) = \frac{1}{m}\sum_{k=1}^m \Psi_k(z)$ and $\Phi(z) = K\Psi_0(z) - S_0\Psi_A(z)$, with $\Phi(0) = K - \mathbb{E}[A]$.

For any $W \ge 0$ with $\Psi(z) = \mathbb{E}[W e^{z Y}]$ analytic on a vertical strip containing $\operatorname{Re}(z) = \alpha$ and $0$:
- **$\alpha < 0$:** $\int_{-\infty}^{k_0} e^{-zy}\,dy = -e^{-zk_0}/z$ converges directly, giving (by Mellin inversion, closing right for $y < k_0$ and left for $y > k_0$):
  $$\mathbb{E}[W\mathbf{1}_{Y < k_0}] = -\frac{1}{\pi}\int_0^\infty \operatorname{Re}\!\left(\frac{e^{-(\alpha + iu)k_0}\,\Psi(\alpha + iu)}{\alpha + iu}\right)du \qquad (\text{pole term} = 0).$$
- **$\alpha > 0$:** Shifting the vertical line from $\alpha_- < 0$ across the simple pole at $z = 0$ (residue $-\Psi(0)$, clockwise contour gives $+2\pi i \Psi(0)$) adds $+\Psi(0)$:
  $$\mathbb{E}[W\mathbf{1}_{Y < k_0}] = \Psi(0) - \frac{1}{\pi}\int_0^\infty \operatorname{Re}\!\left(\frac{e^{-(\alpha + iu)k_0}\,\Psi(\alpha + iu)}{\alpha + iu}\right)du \qquad (\text{pole term} = +\Psi(0)).$$
(For the complementary event $\{Y > k_0\}$, the pole term is $0$ for $\alpha > 0$ and $+\Psi(0)$ for $\alpha < 0$, with the opposite sign in front of the integral.)

**Moment condition and exact Riccati explosion time (Andersen & Piterbarg 2007):**
On a single interval with real $a \in \mathbb{R}$, terminal value $b \in \mathbb{R}$, $\beta = \kappa - \rho\xi a$, $\alpha_0 = \frac{1}{2}a(a-1)$, and $\Delta = \beta^2 - 2\xi^2\alpha_0 = \beta^2 - \xi^2 a(a-1)$, the ODE $D' = \frac{1}{2}\xi^2 D^2 - \beta D + \alpha_0$, $D(0) = b$ explodes to $+\infty$ at:
$$T^*(a, b) = \begin{cases}
\dfrac{2}{\sqrt{-\Delta}}\!\left(\dfrac{\pi}{2} - \arctan\!\left(\dfrac{\xi^2 b - \beta}{\sqrt{-\Delta}}\right)\right), & \Delta < 0, \\[10pt]
\dfrac{2}{\xi^2 b - \beta} \text{ if } \xi^2 b > \beta, \text{ else } +\infty, & \Delta = 0, \\[10pt]
\dfrac{1}{\sqrt{\Delta}}\log\!\left(\dfrac{\xi^2 b - \beta + \sqrt{\Delta}}{\xi^2 b - \beta - \sqrt{\Delta}}\right) \text{ if } \xi^2 b > \beta + \sqrt{\Delta}, \text{ else } +\infty, & \Delta > 0.
\end{cases}$$
(For $b = 0$: explosion occurs when $\Delta < 0$, or when $\Delta \ge 0$, $\alpha_0 > 0$, and $\beta < 0$; for $a \in [0, 1]$, $\alpha_0 \le 0$ so $T^*(a, 0) = +\infty$.) The contour at $\operatorname{Re}(z) = \alpha$ is valid iff on every interval $j = m, \dots, 1$ of the backward recursion for $\Psi_0(\alpha)$ and $\Psi_k(\alpha)$, $\Delta t_j < T^*(a_{k,j}, D_j)$ (so $\Psi_0(\alpha) < \infty$ and $\Psi_k(\alpha) < \infty$).

### 1.4 Smoothing Over the Direction of $\log G$ and Newton Monotonicity
Under GBM, write $X_k = \mu_k + a_k^\top Z$ ($Z \sim \mathcal{N}(0, I_m)$), $\bar{a} = \frac{1}{m}\sum_k a_k$, $\sigma_G = \|\bar{a}\|_2$, and unit direction $e = \bar{a}/\sigma_G$. Decompose $Z = x e + Z_\perp$ with $x = e^\top Z \sim \mathcal{N}(0, 1)$ independent of $Z_\perp = (I - ee^\top)Z$. Then:
- $\log(G/S_0) = \mu_G + \sigma_G x$, so $\{G < K\} \iff \{x < x_G\}$.
- $A(x; Z_\perp) = \sum_{k=1}^m c_k(Z_\perp) e^{w_k x}$ with $c_k(Z_\perp) = \frac{S_0}{m}e^{\mu_k + a_k^\top Z_\perp} > 0$ and $w_k = a_k^\top e = c_k/\sigma_G > 0$.

Because every $c_k > 0$ and $w_k > 0$, $A(x)$ is strictly increasing ($A' > 0$) and strictly convex ($A'' > 0$) with range $(0, \infty)$, so $A(x^*) = K$ has a unique root $x^* = x^*(Z_\perp)$. By AM–GM, $A(x_G) \ge G(x_G) = K = A(x^*)$, hence $x^* \le x_G$. Starting Newton's method at $x_0 = x_G$ on $f(x) = A(x) - K$ (or equivalently on the strictly convex function $\log A(x) - \log K$), convexity guarantees that the tangent line lies below $f$, so $x_n - f(x_n)/f'(x_n) \ge x^*$ and $x_{n+1} \le x_n$: the iterates decrease monotonically to $x^*$ and **never overshoot** below $x^*$.

Conditioned on $Z_\perp$, $\{G < K < A\} = (x^*, x_G)$, so integrating out $x \sim \mathcal{N}(0, 1)$ gives the closed-form smoothed split residual:
$$\mathbb{E}\!\left[(A - K)^+\mathbf{1}_{G < K} \mid Z_\perp\right] = \sum_{k=1}^m c_k e^{\frac{1}{2}w_k^2}\!\left[\Phi(x_G - w_k) - \Phi(x^* - w_k)\right] - K\!\left[\Phi(x_G) - \Phi(x^*)\right].$$

### 1.5 Small-$\sigma^2 T$ Variance Reduction Orders, Constants, and Scaling of Relative Error
Let $\varepsilon = \sigma\sqrt{T}$, $\tau_k = t_k/T \in (0, 1]$, and fix standardized moneyness $x_G = (\log(K/S_0) - \mu_G)/\sigma_G$ (with zero carry $r = q$, or $|r - q|T \ll \sigma\sqrt{T}$). Let $C_{jk} = \min(\tau_j, \tau_k) - \bar{c}_j - \bar{c}_k + v_0$ where $\bar{c}_k = \frac{1}{m}\sum_j \min(\tau_k, \tau_j)$ and $v_0 = \frac{1}{m}\sum_k \bar{c}_k = \sigma_G^2 / \varepsilon^2$. Define $\alpha_k = (\bar{c}_k - v_0)/\sqrt{v_0}$, $\Sigma_\zeta = C - \alpha\alpha^\top$, $M_\perp = \frac{1}{2m}\Sigma_\zeta$, and $a_\alpha = \frac{1}{2m}\|\alpha\|_2^2$.

Writing $\Delta_k = X_k - Y = \varepsilon(\alpha_k x + \zeta_k) + O(\varepsilon^2)$ ($\zeta \sim \mathcal{N}(0, \Sigma_\zeta)$ independent of $x$), we have $(A - G)/G = \varepsilon^2 \tilde{Q}(x, \zeta) + O(\varepsilon^3)$ where $\tilde{Q}(x, \zeta) = \frac{1}{2m}\sum_k (\alpha_k x + \zeta_k)^2$. At $x = x_G$, $\tilde{Q}_G = \tilde{Q}(x_G, \zeta)$ is a non-central quadratic form in $\zeta$ whose exact cumulants are:
$$\kappa_1 = a_\alpha x_G^2 + \operatorname{tr}(M_\perp), \qquad \kappa_r = 2^{r-1}(r-1)!\operatorname{tr}(M_\perp^r) + r!\,2^{r-3}\frac{x_G^2}{m^2}\alpha^\top M_\perp^{r-2}\Sigma_\zeta\alpha \quad (r \ge 2).$$

With $V_0(x_G) = \operatorname{Var}((x_G - x)^+) = (x_G^2 + 1)\Phi(x_G) + x_G\phi(x_G) - (x_G\Phi(x_G) + \phi(x_G))^2$:
1. **Crude MC:** $\operatorname{Var}((K - A)^+) = K^2 v_0 V_0(x_G)\,(\sigma^2 T) + O(\varepsilon^3)$.
2. **Geometric control variate:** $D = (K - G)^+ - (K - A)^+ = K\varepsilon^2\tilde{Q}\mathbf{1}_{x < x_G} + O(\varepsilon^3)$.
   - Unit CV ($\beta = 1$): $\operatorname{Var}(Y_{\text{CV},1}) = K^2 \operatorname{Var}(\tilde{Q}\mathbf{1}_{x < x_G})\,(\sigma^2 T)^2 + O(\varepsilon^5)$.
   - Optimal CV ($\beta = \beta^*$): $\operatorname{Var}(Y_{\text{CV},\beta^*}) = K^2\!\left[\operatorname{Var}(\tilde{Q}\mathbf{1}_{x < x_G}) - \frac{\operatorname{Cov}(\tilde{Q}\mathbf{1}_{x < x_G}, (x_G - x)^+)^2}{V_0(x_G)}\right](\sigma^2 T)^2 + O(\varepsilon^5)$ (note the optimal $\beta^*$ correction enters at the *same* leading order $O(\varepsilon^4)$!).
   - **Gain order:** $O((\sigma^2 T)^{-1})$.
3. **Split estimator ($P_{\text{known}} + R$):** Substituting $x = x_G - (\varepsilon/\sqrt{v_0})u$ ($u \in (0, \tilde{Q}_G)$) gives $\mathbb{E}[R^p \mid Z_\perp] = K^p \frac{\phi(x_G)}{\sqrt{v_0}}\frac{\tilde{Q}_G^{p+1}}{p+1}\varepsilon^{2p+1} + O(\varepsilon^{2p+2})$. Taking $p = 2$ (and noting $(\mathbb{E}[R])^2 = O(\varepsilon^6) \ll \mathbb{E}[R^2]$):
   $$\operatorname{Var}(Y_{\text{split}}) = K^2 \frac{\phi(x_G)}{3\sqrt{v_0}}\,\mathbb{E}[\tilde{Q}_G^3]\,(\sigma^2 T)^{5/2} + O(\varepsilon^6), \qquad \mathbb{E}[\tilde{Q}_G^3] = \kappa_1^3 + 3\kappa_1\kappa_2 + \kappa_3.$$
   - **Gain:** $\dfrac{3 v_0^{3/2} V_0(x_G)}{\phi(x_G)\,\mathbb{E}[\tilde{Q}_G^3]}\,(\sigma^2 T)^{-3/2}$.
4. **Smoothed split ($P_{\text{known}} + \mathbb{E}[R \mid Z_\perp]$):** From $p = 1$, $Y_{\text{smooth}} - P_{\text{known}} = K\frac{\phi(x_G)}{2\sqrt{v_0}}\tilde{Q}_G^2\,\varepsilon^3 + O(\varepsilon^4)$, so:
   $$\operatorname{Var}(Y_{\text{smooth}}) = K^2 \frac{\phi(x_G)^2}{4 v_0}\,\operatorname{Var}(\tilde{Q}_G^2)\,(\sigma^2 T)^3 + O(\varepsilon^7), \qquad \operatorname{Var}(\tilde{Q}_G^2) = \kappa_4 + 4\kappa_3\kappa_1 + 2\kappa_2^2 + 4\kappa_2\kappa_1^2.$$
   - **Gain:** $\dfrac{4 v_0^2 V_0(x_G)}{\phi(x_G)^2\,\operatorname{Var}(\tilde{Q}_G^2)}\,(\sigma^2 T)^{-2}$.

**Scaling of relative error:**
- Since the put price $P_A = K\sqrt{v_0}(x_G\Phi(x_G)+\phi(x_G))\,(\sigma^2 T)^{1/2} + O(\varepsilon^2)$, at fixed sample size $N$ the Monte Carlo **relative standard error** $\text{SE}/P_A$ scales as: $O(N^{-1/2})$ (crude), $O((\sigma^2 T)^{1/2} N^{-1/2})$ (geometric CV), $O((\sigma^2 T)^{3/4} N^{-1/2})$ (split), and $O((\sigma^2 T)^1 N^{-1/2})$ (smoothed split).
- The **relative error of the leading-order asymptotic gain formulas themselves** is $O(\sigma\sqrt{T})$ in general (improving to $O(\sigma^2 T)$ at ATM $x_G = 0$ with $r = q$ by odd/even symmetry).
- **Nonzero carry $(r - q)T$ caveat:** If $r - q \neq 0$ is held fixed as $\sigma\sqrt{T} \to 0$, then $d_k = (r-q)T(\tau_k - \bar{\tau}) = O(1)$ makes $A/G = \frac{1}{m}\sum e^{d_k} + \frac{1}{m}\sum e^{d_k}\eta_k + O(\varepsilon^2)$ have an $O(1)$ deterministic gap and a non-cancelling $O(|r-q|T\cdot\sigma\sqrt{T})$ linear fluctuation, breaking all three $(\sigma^2 T)^{-1}, ^{-3/2}, ^{-2}$ scalings once $|r - q|T \gtrsim \sigma\sqrt{T}$!

---

## 2. Code Audit, Numerical Verification, and Literature Check (post-derivation)

### 2.1 Code Comparison (`mcpricing/conditioning.py`, post-merge with `study/error-vs-time`)
- **Split, `gbm_known_part`, `_joint_transforms`, `heston_known_part`, `_check_moments`:** Every formula matches Section 1.1–1.3 identically. The pole term signs ($+\mathbb{E}[K - A]$ for $c = +1/2$ when $\rho \le 0$; $0$ for $c = -1/2$ when $\rho > 0$) are exact. `_check_moments` implements the exact Riccati explosion test in both $\Delta \ge 0$ (`real > 0`) and $\Delta < 0$ (`atan2(d, -p) > x`) regimes. After merging `study/error-vs-time`, `heston._riccati` also handles equal roots ($d = 0$) cleanly (verified: `log_geometric_transform` returns `1.1740168607769277+0j`, matching our independent pole-free solver to 16 digits), and `heston_known_part` integrates via `heston.half_line` (double-exponential sinh rule with adaptive step halving).
- **`smoothed_remainder`:** Uses Newton on the strictly convex function $\log A(x) - \log K$ starting from $x_G$ (monotone, never overshoots) and 6-point Gauss–Legendre on $[x_A, x_G]$, with an unbiased fallback to the unsmoothed remainder when $|x_G| > 38$ or $s = 0$.
- **`predicted_gains`:** Uses the exact non-central quadratic form cumulants of $V = \frac{1}{m}\sum_k (X_k - \bar{X})^2$ given $\log G$, including `drift - drift.mean()` in `offset` (so it captures the leading drift-variance and drift-volatility cross terms) and the exact optimal CV projection.
- **Real defects / failure modes found in `predicted_gains`:**
  1. **Breakdown and negative variance reduction under strong carry + low volatility:** `split = at_density*d3/3 - (at_density*d2/2)**2` assumes the band width $D = K V / 2$ is much smaller than the scale $K\sigma_G$ over which $f_G$ varies. When $|r - q|T$ is large and $\sigma$ is small (so $V \approx \operatorname{Var}(d_k) \gg \sigma_G$), the band exceeds $\sigma_G$: for $r = 0.20, q = 0, T = 5, m = 12$ at $K = F_G$, at $\sigma = 0.02$ the true split actually *loses* to crude MC (`sim = 0.14` vs `pred = 1.26`), at $\sigma = 0.01$ both split and smoothed split lose to crude MC (`sim = 0.00, 0.28` vs `pred = 3.75, 92.39`), and at $\sigma = 0.005$ `predicted_gains` returns a **negative** split gain (`-0.29`, vs `pred_smooth = 116.58`, `sim = 0.00`).
  2. **Nonzero carry breaks the $(\sigma^2 T)^{-1}, ^{-3/2}, ^{-2}$ power laws:** At fixed $r = 0.05, q = 0$ ($m = 4$, ATM), the empirical log-log slopes vs $\sigma^2 T$ on $\sigma \in [0.05, 0.4]$ drop from `(-1.04, -1.65, -2.13)` at $r = 0$ to `(-1.00, -1.27, -1.67)` because $V$ floors at $\operatorname{Var}(d_k) = O((r-q)^2 T^2)$. Notably, `predicted_gains` still predicts the degraded gains to within a few percent whenever $D \ll K\sigma_G$ (e.g., at $r = 0.05, \sigma = 0.05$, smooth gain is $2.34\times 10^8$ vs $1.40\times 10^9$ at $r=0$, and `predicted_gains` matches to $+1.6\%$).
  3. **Deep OTM floating-point sign noise in `heston_known_part`:** At $K = 50, \rho = +0.7$, where the true known part is essentially $0$, `heston_known_part` returns `-1.38e-15` (harmless rounding noise, matches independent quadrature to `1.38e-15`).

### 2.2 Numerical Verification Summary (`benchmarks/verify_conditioning.py`, saved in `results/verify-references-v1/stage6_conditioning.json`)
- **`gbm_known_part` vs independent 2D exact Gauss–Hermite ($m = 2$, 4 cases including uneven 1d+1y, negative $r$, high vol 5y):** Agrees to $2.6\times 10^{-15}$–$5.0\times 10^{-14}$ (14–15 digits).
- **`heston_known_part` vs independent pole-free Riccati + `scipy.integrate.quad` on a different contour ($c = \pm 0.25$ vs $\pm 0.5$) and brute-force fine-step Euler MC (30,000 antithetic pairs):**
  - Across all 12 valid cases (negative $\rho \in \{-0.8, -0.7, -0.2\}$, positive $\rho \in \{+0.2, +0.6, +0.7\}$, $T$ up to $10\text{y}$, $\xi$ up to $1.4$, far strikes $K = 50, 180$, and near-explosion at $0.98\,T^*$ for both $\rho < 0$ and $\rho > 0$): agrees with independent shifted-contour quadrature to $0.0$–$1.87\times 10^{-13}$ (13–15 digits).
  - All 4 MC cross-checks (neg/pos $\rho$, OTM, Feller-violated) agree within $|z| \le 0.38$.
  - Both past-explosion cases ($1.05\,T^*$ for $\rho = -0.2, a = 1.5$ and $\rho = +0.2, a = -0.5$) cleanly raise `ArithmeticError`.
- **`smoothed_remainder` ($m = 1, 2, 12$, 200 paths each) vs independent exact `brentq` + `ndtr`:**
  - $m = 1$: identically `0.0` (max error `0.0`).
  - $m = 2, 12$ normal/OTM/ITM/uneven/large-carry/flat-path: max absolute error $5.5\times 10^{-15}$–$2.3\times 10^{-14}$.
  - High-vol 5y ($\sigma = 1.0, T = 5.0$, wide band): max absolute error $1.23\times 10^{-11}$ ($m = 2$) and $1.16\times 10^{-9}$ ($m = 12$, max relative $3.5\times 10^{-11}$), confirming 6-point Gauss–Legendre remains accurate to $\ge 10$ digits even at extreme volatility.
- **`predicted_gains` on untested schedules ($m = 2, 4, 52$, uneven 1d+1y and 1m+2m+1y), strikes ($\pm 1\sigma, \pm 2\sigma$), and moderate nonzero $r, q$:**
  - All 13 cases match 150,000-path GBM simulation across 10 orders of magnitude (including `uneven-1d-1y` smoothed gain predicted $1.18\times 10^{11}$ vs simulated $1.10\times 10^{11}$), with relative discrepancies of $O(\sigma\sqrt{T})$ (up to 19–32% at $-2\sigma$ / $\sigma = 0.8$ OTM, shrinking to $\le 5\%$ as $\sigma \to 0.05$).
  - Volatility sweeps at $m = 4, r = q = 0$ ($\sigma \in [0.05, 0.4]$) confirm log-log slopes near $(-1, -3/2, -2)$ at ATM (`-1.04, -1.65, -2.13`), $+1\sigma$ (`-0.99, -1.62, -2.04`), and $-1\sigma$ (`-1.06, -1.70, -2.19`).

### 2.3 Literature Note on the Three Orders
Web searches across bibliographic records for Curran (1994), Rogers and Shi (1995), Nielsen and Sandmann (2003), Lord (2006), Dingeç and Hörmann (2013, *Insurance: Mathematics and Economics*), and Dingeç, Sak and Hörmann (2015, *Review of Finance*) confirm the algorithmic lineage: conditioning on $G$ and lower/upper pricing bounds come from Curran (1994), Rogers and Shi (1995), Nielsen and Sandmann (2003), and Lord (2006), while combining the $\{G < K\}$ control/split with conditional Monte Carlo (including under Heston) is developed by Dingeç and Hörmann (2013) and Dingeç, Sak and Hörmann (2015). None of the bibliographic records or summaries accessible without paywalled full-text access state the explicit three-order variance-reduction law $(\sigma^2 T)^{-1}, (\sigma^2 T)^{-3/2}, (\sigma^2 T)^{-2}$ with quadratic-form cumulant constants (because full PDFs of those six papers were not opened, we do not quote unverified text or rule out passing remarks inside them).
