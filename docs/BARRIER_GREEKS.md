# Discretely Monitored Down-and-Out Put: Reference and Greek Estimators

Under risk-neutral geometric Brownian motion, $X_t = \log S_t$ evolves across monitoring dates $0 = t_0 < t_1 < \dots < t_m = T$ with independent Gaussian increments

$$X_{t_i} - X_{t_{i-1}} = \mu_i + s_i Z_i, \qquad Z_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1),$$

where $\Delta t_i = t_i - t_{i-1}$, $\mu_i = (r - q - \tfrac{1}{2}\sigma^2)\Delta t_i$, and $s_i = \sigma\sqrt{\Delta t_i}$. With $0 < B < \min(S_0, K)$, the discounted down-and-out European put payoff is

$$Y(S_0, \sigma) = e^{-rT}(K - S_T)^+ \prod_{i=1}^m \mathbf{1}_{\{S_{t_i} > B\}}.$$

---

## 1. Deterministic reference (`barrier_put_reference`)

Write $b = \log B$, $k = \log K$, $x_0 = \log S_0$, and let $p_j(x)$ be the sub-probability density of $X_{t_j}$ restricted to survival $\{X_{t_1} > b, \dots, X_{t_j} > b\}$, supported on $(b, \infty)$:

$$p_1(x) = \frac{1}{s_1}\phi\!\left(\frac{x - x_0 - \mu_1}{s_1}\right), \qquad p_j(y) = \int_b^\infty \frac{1}{s_j}\phi\!\left(\frac{y - x - \mu_j}{s_j}\right) p_{j-1}(x)\,dx.$$

The final step $[t_{m-1}, t_m]$ is integrated in closed form: conditional on $X_{t_{m-1}} = x$, the undiscounted terminal expectation is

$$h(x) = K\bigl[\Phi(z_k) - \Phi(z_b)\bigr] - e^{x + (r - q)\Delta t_m}\bigl[\Phi(z_k - s_m) - \Phi(z_b - s_m)\bigr],$$

with $z_b = (b - x - \mu_m)/s_m$ and $z_k = (k - x - \mu_m)/s_m$. Using the identities $e^{x + (r-q)\Delta t_m}\phi(z_k - s_m) = K\phi(z_k)$ and $e^{x + (r-q)\Delta t_m}\phi(z_b - s_m) = B\phi(z_b)$, differentiating $h$ yields

$$\partial_x h(x) = -e^{x + (r-q)\Delta t_m}\bigl[\Phi(z_k - s_m) - \Phi(z_b - s_m)\bigr] + \frac{K - B}{s_m}\phi(z_b),$$

$$\partial_x^2 h(x) - \partial_x h(x) = \frac{K}{s_m}\bigl[\phi(z_k) - \phi(z_b)\bigr] + \frac{K - B}{s_m^2} z_b \phi(z_b),$$

$$\partial_\sigma h(x) = K\sqrt{\Delta t_m}\bigl[\phi(z_k) - \phi(z_b)\bigr] + \frac{K - B}{\sigma} z_b \phi(z_b).$$

Because the survival indicator places a jump at $b$, a global trapezoidal rule loses spectral accuracy across the barrier. We instead integrate on composite Gauss-Legendre panels starting at $\max(b, x_0 + \min_j \sum_{i \le j}\mu_i - w\sigma\sqrt{t_{m-1}})$; every integrand is entire on each panel.

For $m \ge 2$, $x_0$ enters only $p_1(x)$ with $\partial_{x_0} p_1 = (z_1/s_1)p_1$ and $\partial_{x_0}^2 p_1 = ((z_1^2 - 1)/s_1^2)p_1$, which pass linearly through the fixed transition operator. Volatility $\sigma$ enters every transition kernel via $\partial_\sigma K_j = K_j((z_j^2 - 1)/\sigma - z_j\sqrt{\Delta t_j})$ and the terminal function $h(x)$, giving exact derivatives under the integral:

$$V = e^{-rT}\!\int_b^\infty h\,p_{m-1}\,dx, \quad \Delta = \frac{e^{-rT}}{S_0}\!\int_b^\infty h\,\partial_{x_0} p_{m-1}\,dx,$$

$$\Gamma = \frac{e^{-rT}}{S_0^2}\!\int_b^\infty h\,(\partial_{x_0}^2 p_{m-1} - \partial_{x_0} p_{m-1})\,dx, \quad \mathcal{V} = e^{-rT}\!\int_b^\infty (\partial_\sigma h\,p_{m-1} + h\,\partial_\sigma p_{m-1})\,dx.$$

The reported `refinement` is the maximum change in price, delta, gamma or vega when the panel density is increased by $1.5\times$ and the domain width by $+1\sigma$; it is a deterministic diagnostic, not a standard error.

### Continuous barrier and Broadie-Glasserman-Kou shift (`continuous_down_and_out_put`)

By the reflection principle for Brownian motion with drift $\nu = r - q - \frac{1}{2}\sigma^2$ and $\lambda = 2\nu/\sigma^2$, the continuous down-and-out put for $B < \min(S_0, K)$ is $V_{\text{cont}}(S_0, K, B) = e^{-rT}[h(\log S_0; T) - (B/S_0)^\lambda h(\log(B^2/S_0); T)]$. Broadie, Glasserman and Kou (1997) approximate uniform discrete monitoring by shifting the lower barrier outward to $B_{\text{BGK}} = B\exp(-\beta\sigma\sqrt{T/m})$ with $\beta = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5825971579390107$, improving the approximation error from $O(m^{-1/2})$ to $O(m^{-1})$.

---

## 2. Monte Carlo estimators of price, delta and vega

Every estimator in `mcpricing/barrier.py` estimates $(V, \Delta, \mathcal{V})$ from $n$ independent observations (one simulated path or CRN path tuple per observation) and reports IID sample standard errors. Efficiency comparisons use variance per path times CPU seconds per path, timed while holding `bench.lock`; path and step evaluations are reported as well; pilot tuning costs are tracked separately on disjoint random streams.

### (a) Naive pathwise (`estimate_naive_pathwise`) — biased

Differentiating $(K - S_T)^+$ inside $\prod_{i=1}^m \mathbf{1}_{\{S_{t_i} > B\}}$ and ignoring the indicator discontinuity gives

$$\hat{\Delta}_{\text{PW}} = -e^{-rT}\frac{S_T}{S_0}\mathbf{1}_{\{S_T < K\}}\prod_{i=1}^m \mathbf{1}_{\{S_{t_i} > B\}}, \qquad \hat{\mathcal{V}}_{\text{PW}} = -e^{-rT} S_T(W_T - \sigma T)\mathbf{1}_{\{S_T < K\}}\prod_{i=1}^m \mathbf{1}_{\{S_{t_i} > B\}}.$$

In the distributional sense, $\partial_\theta \prod_i \mathbf{1}_{\{X_{t_i} > b\}} = \sum_{j=1}^m (\partial_\theta X_{t_j})\,\delta(X_{t_j} - b)\prod_{i \neq j}\mathbf{1}_{\{X_{t_i} > b\}}$. On $\{X_{t_j} = b\}$ we have $\partial_{S_0} X_{t_j} = 1/S_0$ and $\partial_\sigma X_{t_j} = W_{t_j} - \sigma t_j = (\log(B/S_0) - (r - q + \tfrac{1}{2}\sigma^2)t_j)/\sigma \equiv c_j(\sigma)$, both deterministic. By the Markov property at $t_j$, the exact omitted boundary terms are

$$\Delta - \mathbb{E}[\hat{\Delta}_{\text{PW}}] = \frac{1}{S_0}\sum_{j=1}^m e^{-r t_j} p_j(b^+) v_j(b^+) = -\frac{B}{S_0}\frac{\partial V}{\partial B} > 0,$$

$$\mathcal{V} - \mathbb{E}[\hat{\mathcal{V}}_{\text{PW}}] = \sum_{j=1}^m e^{-r t_j} c_j(\sigma)\, p_j(b^+) v_j(b^+),$$

where $v_j(b^+)$ is the continuation value at $(t_j, S_{t_j} = B^+)$ with $v_m(b^+) = K - B$. Because $\hat{\Delta}_{\text{PW}} \le 0$ everywhere while the true delta near the barrier is positive, naive pathwise fails both in magnitude and sign. `naive_pathwise_bias_reference` computes both boundary sums deterministically.

### (b) Central finite differences with CRN (`tune_central_fd`, `estimate_central_fd`) — biased

For bump $h > 0$ on $\theta \in \{S_0, \sigma\}$ using shared Gaussian shocks $Z$,

$$\hat{D}_{\text{FD}}(h) = \frac{Y(\theta + h; Z) - Y(\theta - h; Z)}{2h}.$$

Taylor expansion of the smooth value function $V(\theta)$ gives $\text{Bias}(h) = \tfrac{1}{6}V'''(\theta) h^2 + O(h^4) = C_B h^2 + O(h^4)$. Because $Y$ jumps by $O(1)$ on paths that cross the barrier between $\theta - h$ and $\theta + h$—an event of probability $O(h)$—the variance blows up as $h \to 0$:

$$\operatorname{Var}(\hat{D}_{\text{FD}}(h)) = \frac{\mathbb{E}[(Y(\theta + h) - Y(\theta - h))^2]}{4h^2} - O(1) = \frac{C_V}{h} + O(1).$$

Minimising $\operatorname{MSE}_n(h) \approx C_B^2 h^4 + C_V / (nh)$ yields $h^* \approx (C_V / (4 C_B^2 n))^{1/5} \propto n^{-1/5}$ and optimal $\operatorname{RMSE} \propto n^{-2/5}$, slower than the canonical $n^{-1/2}$ Monte Carlo rate. One independent observation evaluates 5 path payoffs (base, $\pm h_S$, $\pm h_\sigma$) over 3 GBM trajectories (spot bumps rescale the base trajectory). `tune_central_fd` chooses $(h_S, h_\sigma)$ on an independent pilot stream without accessing the deterministic reference.

### (c) Likelihood ratio / score function (`estimate_likelihood_ratio`) — unbiased

The payoff $Y(X)$ depends on $(S_0, \sigma)$ only through the Gaussian transition density $f(X; S_0, \sigma) = \prod_{i=1}^m \phi(Z_i)/s_i$ whose support is independent of $(S_0, \sigma)$. Since $0 \le Y \le e^{-rT} K$ is bounded, differentiating under the integral requires no continuity of $Y$:

$$w_\Delta = \frac{\partial \log f}{\partial S_0} = \frac{Z_1}{S_0 \sigma \sqrt{\Delta t_1}}, \qquad w_{\mathcal{V}} = \frac{\partial \log f}{\partial \sigma} = \sum_{i=1}^m \left(\frac{Z_i^2 - 1}{\sigma} - Z_i\sqrt{\Delta t_i}\right),$$

and $\mathbb{E}[Y w_\Delta] = \Delta$, $\mathbb{E}[Y w_{\mathcal{V}}] = \mathcal{V}$ exactly. However, $\mathbb{E}[w_\Delta^2] = 1/(S_0^2 \sigma^2 \Delta t_1) = O(m)$ as $\Delta t_1 \to 0$, and $\operatorname{Var}(w_{\mathcal{V}}) = 2m/\sigma^2 + T = O(m)$, so both delta and vega variances grow linearly with $m$.

### (d) One-step survival (`estimate_one_step_survival`) — unbiased

Following Glasserman and Staum (2001), at each step $i = 1, \dots, m$ we condition on survival $\{X_i > b\}$ given $X_{i-1}$. Setting $a_i = (b - X_{i-1} - \mu_i)/s_i$ and $p_i = \Phi(-a_i)$, we draw $Z_i > a_i$ from independent $U_i \sim \text{Uniform}(0, 1)$ via

$$\Phi(-Z_i) = U_i \Phi(-a_i), \qquad X_i = X_{i-1} + \mu_i + s_i Z_i, \qquad W_m = \prod_{i=1}^m p_i = e^{L_m}.$$

In code this is `Z = -norm_ppf(u * Phi(-a))` with Wichura's AS 241 inverse from `mcpricing/qmc.py`, whose relative error is about $10^{-15}$. The code behind `results/barrier-greeks-v1` (commit `6996d6e`) used Acklam's approximation instead, whose relative error is up to $1.15 \times 10^{-9}$. That made its two one-step-survival estimators biased by a comparable amount; `results/barrier-greeks-v2` measures the difference.

The weighted payoff $Y_{\text{OSS}} = e^{-rT} W_m (K - e^{X_m})^+$ has expectation $V$ and is continuous in $(S_0, \sigma)$ for fixed $U$ (only a Lipschitz kink at $S_T = K$), restoring unbiased pathwise differentiation. Writing dot for $\partial_\theta$ and $\lambda(z) = \phi(z)/\Phi(-z)$ for the inverse Mills ratio, differentiating $\Phi(-Z_i) = U_i \Phi(-a_i)$ gives

$$\dot{Z}_i = \frac{\lambda(a_i)}{\lambda(Z_i)}\dot{a}_i, \qquad \dot{L}_i = \dot{L}_{i-1} - \lambda(a_i)\dot{a}_i.$$

Since $Z_i > a_i$ and $\lambda$ is strictly increasing, $0 < \lambda(a_i)/\lambda(Z_i) < 1$ always; using $\Phi(-Z_i) = U_i\Phi(-a_i)$, this ratio evaluates stably without a second `erfc` call as $\lambda(a_i)/\lambda(Z_i) = \exp(\log U_i + \tfrac{1}{2}(Z_i - a_i)(Z_i + a_i))$.

- For $\theta = S_0$ ($\dot{X}_0 = 1/S_0$): $\dot{a}_i = -\dot{X}_{i-1}/s_i$ and $\dot{X}_i = (1 - \lambda(a_i)/\lambda(Z_i))\dot{X}_{i-1}$.
- For $\theta = \sigma$ ($\dot{X}_0 = 0$): $\dot{a}_i = -\dot{X}_{i-1}/s_i + (s_i - a_i)/\sigma$ and
  $$\dot{X}_i = \left(1 - \frac{\lambda(a_i)}{\lambda(Z_i)}\right)\dot{X}_{i-1} + \sqrt{\Delta t_i}\left[(Z_i - s_i) + \frac{\lambda(a_i)}{\lambda(Z_i)}(s_i - a_i)\right].$$

At maturity, product-rule differentiation gives

$$\dot{Y}_{\text{OSS}} = e^{-rT} W_m \bigl[(K - S_T)^+ \dot{L}_m - S_T \mathbf{1}_{\{S_T < K\}} \dot{X}_m\bigr].$$

### (e) Rao-Blackwellized one-step survival (`estimate_oss_conditional`) — unbiased

Simulating steps $1, \dots, m - 1$ by one-step survival and integrating the final step $[t_{m-1}, t_m]$ in closed form with $h(X_{m-1})$ and its derivatives gives

$$Y_{\text{RB}} = e^{-rT} W_{m-1} h(X_{m-1}), \qquad \Delta_{\text{RB}} = e^{-rT} W_{m-1}\bigl[h\,\dot{L}_{m-1}^{(S_0)} + h_x\,\dot{X}_{m-1}^{(S_0)}\bigr],$$

$$\mathcal{V}_{\text{RB}} = e^{-rT} W_{m-1}\bigl[h\,\dot{L}_{m-1}^{(\sigma)} + h_x\,\dot{X}_{m-1}^{(\sigma)} + h_\sigma\bigr].$$

This removes the terminal kink at $K$, requires no pilot tuning, is exact (zero variance) at $m = 1$, and strictly reduces variance relative to plain one-step survival.
