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
