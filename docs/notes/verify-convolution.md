# Independent Verification of `mcpricing/convolution.py`

## 1. Independent Derivations (written before reading `mcpricing/convolution.py`)

### 1.1 Model and Nested Recursion for the Discrete Arithmetic Average

Under risk-neutral GBM with spot $S_0 > 0$, rate $r$, dividend yield $q$, volatility $\sigma > 0$, and fixing dates $0 = t_0 < t_1 < \dots < t_m = T$ with $\Delta t_k = t_k - t_{k-1} > 0$:
$$S_{t_k} = S_{t_{k-1}} e^{R_k}, \qquad R_k \sim \mathcal{N}(\mu_k, s_k^2) \text{ independently},$$
where $\mu_k = (r - q - \tfrac{1}{2}\sigma^2)\Delta t_k$ and $s_k = \sigma\sqrt{\Delta t_k}$.

The discrete arithmetic average factors from the inside out:
$$A = \frac{1}{m}\sum_{k=1}^m S_{t_k} = \frac{S_0}{m} e^{R_1}\!\left(1 + e^{R_2}\!\left(1 + \dots\left(1 + e^{R_m}\right)\dots\right)\right).$$
Define $Y_m = R_m$ and, for $k = m-1, m-2, \dots, 1$,
$$Y_k = R_k + \log(1 + e^{Y_{k+1}}).$$
By induction, $e^{Y_k} = \sum_{j=k}^m S_{t_j}/S_{t_{k-1}}$, so $e^{Y_1} = mA/S_0$ and $A = \frac{S_0}{m} e^{Y_1}$.

Let $p(y) = f_1(y)$ be the density of $Y_1$ (independent of $S_0$ and $K$), and let $y^* = \log(mK/S_0)$. The put price, delta, and gamma are:
$$P = e^{-rT}\int_{-\infty}^{y^*} \!\left(K - \frac{S_0}{m}e^y\right) f_1(y)\,dy,$$
$$\Delta = \frac{\partial P}{\partial S_0} = -e^{-rT}\int_{-\infty}^{y^*} \frac{e^y}{m} f_1(y)\,dy, \qquad \Gamma = \frac{\partial^2 P}{\partial S_0^2} = e^{-rT}\frac{K}{S_0^2} f_1(y^*),$$
using that the payoff vanishes at $y^*$ and $\partial y^*/\partial S_0 = -1/S_0$.

### 1.2 Density Recursion and Closed Form for the First Step

Because $R_k$ is independent of $Y_{k+1}$ (which depends only on $R_{k+1}, \dots, R_m$), the densities $f_k$ of $Y_k$ satisfy:
- **First step ($k = m$, closed form):** $Y_m = R_m \sim \mathcal{N}(\mu_m, s_m^2)$, so
  $$f_m(y) = \phi_{s_m}(y - \mu_m) = \frac{1}{\sqrt{2\pi}\,s_m}\exp\!\left(-\frac{(y - \mu_m)^2}{2 s_m^2}\right).$$
  (Equivalently, if the recursion is written in $W_k = \log(1 + e^{Y_{k+1}}) > 0$, then $W_{m-1} = \log(1 + e^{R_m})$ has closed-form density $\phi_{s_m}(\log(e^w-1)-\mu_m)\frac{e^w}{e^w-1}$ on $(0,\infty)$, but working in $Y_k$ keeps the support on $\mathbb{R}$ and avoids the boundary at $w=0$.)
- **Recursion ($k = m-1, \dots, 1$):**
  $$f_k(y) = \int_{-\infty}^{\infty} K_k(y, x)\, f_{k+1}(x)\,dx, \qquad K_k(y, x) = \frac{1}{\sqrt{2\pi}\,s_k}\exp\!\left(-\frac{(y - \mu_k - \log(1 + e^x))^2}{2 s_k^2}\right).$$

### 1.3 Derivative of the Transition Density w.r.t. $\sigma$ and Vega

Let $u = y - \mu_k - \log(1 + e^x)$ and $z = u / s_k$. Since $\partial_\sigma s_k = s_k / \sigma$ and $\partial_\sigma \mu_k = -\sigma\Delta t_k = -s_k^2/\sigma$ (hence $\partial_\sigma u = s_k^2/\sigma$),
$$\frac{\partial \log K_k}{\partial \sigma} = -\frac{1}{s_k}\frac{s_k}{\sigma} - \frac{u}{s_k^2}\frac{s_k^2}{\sigma} + \frac{u^2}{s_k^3}\frac{s_k}{\sigma} = \frac{z^2 - 1 - u}{\sigma} = \frac{z^2 - 1 - s_k z}{\sigma}.$$
Thus
$$\frac{\partial K_k}{\partial \sigma}(y, x) = \frac{z^2 - 1 - s_k z}{\sigma}\, K_k(y, x), \qquad \text{with } \int_{-\infty}^{\infty} \frac{\partial K_k}{\partial \sigma}(y, x)\,dy = 0.$$
For the base step $k = m$ ($z_m = (y - \mu_m)/s_m$),
$$\frac{\partial f_m}{\partial \sigma}(y) = \frac{z_m^2 - 1 - s_m z_m}{\sigma}\, f_m(y).$$
Differentiating the density recursion $f_k(y) = \int K_k(y, x) f_{k+1}(x)\,dx$ by the product rule gives two terms:
$$\frac{\partial f_k}{\partial \sigma}(y) = \int_{-\infty}^{\infty} \frac{\partial K_k}{\partial \sigma}(y, x)\, f_{k+1}(x)\,dx + \int_{-\infty}^{\infty} K_k(y, x)\, \frac{\partial f_{k+1}}{\partial \sigma}(x)\,dx.$$
The second term propagates the volatility sensitivity of the later density $f_{k+1}$ (from times $t_{k+1},\dots,t_m$) through step $k$. Since $y^* = \log(mK/S_0)$ is independent of $\sigma$,
$$\mathcal{V} = \frac{\partial P}{\partial \sigma} = e^{-rT}\int_{-\infty}^{y^*} \!\left(K - \frac{S_0}{m}e^y\right) \frac{\partial f_1}{\partial \sigma}(y)\,dy.$$
(For $m=1$, this evaluates analytically to $S_0 e^{-qT}\sqrt{T}\,\phi(d_1)$.)

### 1.4 Truncation Bound (`_grid`)

Write $R_j = \mu_j + s_j Z_j$ with $Z = (Z_k, \dots, Z_m) \sim \mathcal{N}(0, I)$. Then $Y_k(Z) = \log\sum_{j=k}^m A_j$, where $A_j = \exp\big(\sum_{i=k}^j R_i\big) > 0$.

1. **Gradient norm:** For $\ell \in \{k, \dots, m\}$,
   $$\frac{\partial Y_k}{\partial Z_\ell} = s_\ell\, w_\ell, \qquad w_\ell = \frac{\sum_{j=\ell}^m A_j}{\sum_{j=k}^m A_j} \in (0, 1].$$
   Hence $\|\nabla_Z Y_k\|_2^2 = \sum_{\ell=k}^m s_\ell^2 w_\ell^2 \le \sum_{\ell=k}^m s_\ell^2 = \sigma^2(t_m - t_{k-1}) =: V_k$. So $Y_k$ is $\sqrt{V_k}$-Lipschitz in $Z$.
2. **Gaussian concentration (Borell–TIS):** For any $\lambda > 0$,
   $$\mathbb{P}\!\left(Y_k - \mathbb{E}[Y_k] > \lambda\sqrt{V_k}\right) \le e^{-\lambda^2/2}, \qquad \mathbb{P}\!\left(Y_k - \mathbb{E}[Y_k] < -\lambda\sqrt{V_k}\right) \le e^{-\lambda^2/2}.$$
3. **Jensen on both sides for $\mathbb{E}[Y_k]$:** Let $M_j = \sum_{i=k}^j R_i$.
   - Upper bound ($\log$ concave): $\mathbb{E}[Y_k] \le \log\!\left(\sum_{j=k}^m \mathbb{E}[e^{M_j}]\right) = \log\!\left(\sum_{j=k}^m e^{(r-q)(t_j - t_{k-1})}\right) =: \overline{\mu}_k$.
   - Lower bound ($\operatorname{LSE}(m) = \log\sum e^{m_j}$ convex): $\mathbb{E}[Y_k] \ge \log\!\left(\sum_{j=k}^m e^{\mathbb{E}[M_j]}\right) = \log\!\left(\sum_{j=k}^m e^{(r-q-\frac{1}{2}\sigma^2)(t_j - t_{k-1})}\right) =: \underline{\mu}_k$.
   - Therefore $[a_k, b_k] = [\underline{\mu}_k - \lambda\sqrt{V_k},\; \overline{\mu}_k + \lambda\sqrt{V_k}]$ satisfies $\mathbb{P}(Y_k \notin [a_k, b_k]) \le 2 e^{-\lambda^2/2}$.

**Correctness caveats, including at recursion edges:**
- Each individual inequality above is mathematically valid.
- **Accumulation over $m$ steps:** With positive kernels $K_k \ge 0$, truncating $f_k$ to $[a_k, b_k]$ at every step gives $\|f_1 - \tilde{f}_1\|_{L^1} \le \sum_{k=1}^m \mathbb{P}(Y_k \notin [a_k, b_k]) \le 2 m e^{-\lambda^2/2}$ (a factor of $m$ worse than the single-step bound).
- **Pointwise accuracy at edges:** At the right edge $y = b_k$, the kernel $K_k(b_k, x)$ peaks around $x^* \approx \overline{\mu}_{k+1} + \frac{1}{2}s_k^2 + \lambda\sqrt{V_{k+1}+s_k^2} > b_{k+1}$, so the relative error in $f_k(y)$ near $y = b_k$ is $O(1)$ even though the absolute mass lost is $\le e^{-\lambda^2/2}$. If $y^* = \log(mK/S_0)$ lies near or outside $[a_1, b_1]$, $\Gamma \propto f_1(y^*)$ loses relative accuracy (though $\Gamma$ itself is exponentially tiny).
- **Vega weighting:** The factor $(z^2 - 1 - s_k z)/\sigma$ is unbounded, so the tail error in $\partial_\sigma f_k$ is $O(\lambda^2 e^{-\lambda^2/2} / \sigma)$ rather than $e^{-\lambda^2/2}$.
- **Single-grid pitfall:** If one uses a single fixed grid for all $k$, it must cover $\bigcup_k [a_k, b_k]$ (not just $[a_1, b_1]$), because $\mathbb{E}[Y_m] \approx 0$ while $\mathbb{E}[Y_1] \approx \log m$, which can differ by far more than $\lambda\sqrt{V_1}$ when $\sigma\sqrt{T}$ is small.

### 1.5 Trapezoidal Rule Convergence and Aliasing Error Estimate

By the Poisson summation formula, for a smooth rapidly decaying integrand $g_y(x) = K_k(y, x) f_{k+1}(x)$ integrated on step $h$ (ignoring the exponentially small endpoint truncation error):
$$T_h(g_y) - \int_{-\infty}^{\infty} g_y(x)\,dx = \sum_{n \neq 0} e^{2\pi i n x_0 / h}\,\hat{g}_y\!\left(\frac{2\pi n}{h}\right).$$
Two mechanisms govern $|\hat{g}_y(2\pi/h)|$:
1. **Gaussian kernel width (small/moderate $s_k$):** Locally $g_y(x)$ is a product of $K_k(y, x)$ (width $s_k / g'(x)$ in $x$, where $g'(x) = \frac{e^x}{1+e^x} \in (0, 1)$) and $f_{k+1}(x)$ (width $\approx \sigma_{k+1}$). The effective Gaussian width of the integrand is
   $$s_{\text{eff}}(x) = \left(\frac{g'(x)^2}{s_k^2} + \frac{1}{\sigma_{k+1}^2}\right)^{-1/2}.$$
   With $\rho = s_k / h$ points per standard deviation $s_k$, the fundamental alias $\omega = 2\pi/h$ has Gaussian decay
   $$2\exp\!\left(-2\pi^2 \frac{s_{\text{eff}}^2}{h^2}\right) = 2\exp\!\left(-2\pi^2 \rho^2 \frac{s_{\text{eff}}^2}{s_k^2}\right).$$
   - In the limit $\sigma_{k+1} \gg s_k$ and $g'(x) \approx 1$: $s_{\text{eff}} \approx s_k$, giving $2\exp(-2\pi^2 \rho^2)$:
     - $\rho = 1.00$: $5.4 \times 10^{-9}$
     - $\rho = 1.25$: $8.0 \times 10^{-14}$
     - $\rho = 1.50$: $1.0 \times 10^{-19}$
     - $\rho = 2.00$: $1.0 \times 10^{-34}$
   - At the tightest step ($k = m-1$ with equal $s_{m-1} = s_m = s$):
     - Near $x = 0$ ($g'(0) = 1/2$): $s_{\text{eff}}^2 / s^2 = 4/5$, giving $2\exp(-1.6\pi^2 \rho^2)$ ($2.8\times 10^{-7}$ at $\rho=1$, $4.0\times 10^{-11}$ at $\rho=1.25$, $7.3\times 10^{-16}$ at $\rho=1.5$).
     - In the upper tail $x \gg 0$ ($g'(x) \to 1$): $s_{\text{eff}}^2 / s^2 \to 1/2$, giving $2\exp(-\pi^2 \rho^2)$ ($1.0\times 10^{-4}$ at $\rho=1$, $4.0\times 10^{-7}$ at $\rho=1.25$, $4.5\times 10^{-10}$ at $\rho=1.5$, $1.4\times 10^{-17}$ at $\rho=2$).
   - Note that the final step $f_1$ is integrated against the smooth payoff on $(-\infty, y^*]$; oscillatory aliases $e^{2\pi i n y / h}$ partly cancel upon integration over $y$, whereas pointwise quantities like $\Gamma \propto f_1(y^*)$ see the full pointwise alias.
2. **Complex branch points of $\log(1 + e^x)$ (large $s_k$):** $\log(1 + e^x)$ has branch points at $x = \pm i\pi$, restricting analyticity of $K_k(y, x)$ to $|\operatorname{Im}(x)| < \pi$. Balancing $e^{-2\pi v/h} e^{v^2 / (2 s_{\text{eff}}^2)}$ over $v \in (0, \pi)$ shows that once $h < 2 s_{\text{eff}}^2$ (i.e. $s_k \gtrsim 1/\rho$), the saddle hits $v = \pi$ and the aliasing error degrades to
   $$\sim C \exp\!\left(-\frac{2\pi^2}{h} + \frac{\pi^2}{2 s_{\text{eff}}^2}\right).$$
   Thus the required step is set by **both** $h \le s_{\min}/\rho$ (smallest step std) **and** $h$ bounded above by an $O(1)$ constant (e.g. $h \lesssim 0.5$–$1.0$) when $s_k$ is large!
3. **Kink in the final payoff:** $(K - \frac{S_0}{m}e^y)^+$ is only $C^0$ at $y^* = \log(mK/S_0)$, so the final payoff integral must split at $y^*$ (or integrate analytically/smoothly on $(-\infty, y^*]$) to preserve exponential convergence.

---

## 2. Comparison with `mcpricing/convolution.py` (read after Section 1)

Every formula in `mcpricing/convolution.py` was checked line by line against Section 1:

### 2.1 Agreements
- **Nested recursion (`L_k = X_k + log(1 + e^{L_{k+1}})`):** Identical to Section 1.1 (`Y_k`). Uses `np.logaddexp(0.0, u)` for overflow-safe $\log(1+e^u)$.
- **Transition kernel and density recursion:** Identical to Section 1.2, evaluated in row blocks of 512 with the unweighted trapezoidal rule (`step`).
- **Volatility derivative (`density_vega`) and vega recursion:** `((z*z-1)/sigma - z*math.sqrt(dt[k]))` matches $\frac{z^2-1-s_k z}{\sigma}$ identically; both the transition-kernel derivative term and the propagated `kernel @ density_vega` term are present.
- **First-step closed form:** Instead of integrating down to $L_1$ and splitting a numerical integral at $y^* = \log(mK/S_0)$, the code stops the recursion at $L_2$ and integrates $X_1$ analytically via the Black formula on effective spot $c = S_0(1+e^u)/m$, with `growth = exp((r-q)*dt[0])`, `discount = exp(-r*T)`. The chain-rule factors `scale = (1+e^u)/m` for delta, `scale**2` for gamma, and the two-term vega `integrate(put_vega, density) + integrate(put, density_vega)` are all exact. The `m = 1` branch reduces exactly to Black–Scholes.

### 2.2 Differences and Subtle Limitations Found
1. **Lower bound in `_grid`:** Uses AM–GM (`math.log(len(mean)) + mean.mean() - width*sd`), which is valid though looser than the log-sum-exp convexity lower bound $\log\sum e^{\mathbb{E}[M_j]} - \text{width}\cdot\text{sd}$ (so the left grid is slightly wider than necessary under large drift).
2. **Accumulation and edge accuracy in `_grid`:** The docstring states `P(|L - E L| > w sd) <= 2 exp(-w^2/2)` for a single step; across $m-1$ steps the $L^1$ truncation bound is $2(m-1)e^{-w^2/2}$, and at the right edge of each step `new[-1] - drifts[k]` exceeds `nodes[-1]` so the far-edge density has $O(1)$ relative (though $O(e^{-w^2/2})$ absolute) error. Also, `forward_error` integrates $e^u f_2(u)$ whose tilted mean shifts right by up to $\sigma^2(T - t_1)$, so for very large $\sigma\sqrt{T}$ `forward_error` degrades before `price` does.
3. **No upper cap on `step` for large $s_{\min}$:** `step = float(sds.min()) / points_per_sd` only scales with $s_{\min}$, ignoring the complex branch points of $\log(1+e^u)$ at $u = \pm i\pi$. When $s_{\min} \gtrsim 1$ (e.g., $\sigma=1, T=5, m=2$, where $s = 1.581$), aliasing switches from $\exp(-2\pi^2\rho^2)$ to $\exp(-2\pi^2/h) = \exp(-2\pi^2\rho/s)$ — linear rather than quadratic in $\rho$ (confirmed below). At the default `points_per_sd=3.0` (refined to `4.5`), `step` stays $\le 0.53$ even at $s=1.58$, keeping error near $10^{-16}$, but at larger $s$ (e.g. $s > 2$) or smaller `points_per_sd` it degrades.
4. **`gamma` omitted from `refinement`:** Line 132 computes `refinement = max(abs(fine[key]-coarse[key]) for key in ("price", "delta", "vega"))`, omitting `gamma` even though `put_gamma` is sharper than `put` or `put_delta`.
5. **Global `sds.min()` step across all recursion levels:** A single tiny gap forces `step = sds.min()/points_per_sd` on every grid (even where the range is $O(\sigma\sqrt{T})$), causing $O(N^2)$ runtime/memory blowup on highly uneven schedules. A fixing at $t_1 = 0$ would divide by zero (`sds[0] == 0`).

### 2.3 Measured Aliasing Error vs. Theory (`width=12.0`, reference at `points_per_sd=6.0` / `8.0`)

Measured with `mcpricing.convolution._solve` on `workbench.asian_cases()` (with calendar-day times `d/365`) plus a large-$s$ stress case ($m=2, \sigma=1.0, T=5.0, s=1.581$):

| Case | $\rho$ | `dPrice` | `dDelta` | `dGamma` | `dVega` | `mass_error` | $2e^{-2\pi^2\rho^2}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `monthly-K100` ($m=12, \sigma=0.2$) | 1.00 | 3.09e-09 | 3.70e-09 | 1.45e-09 | 9.34e-07 | 9.80e-09 | 5.35e-09 |
| | 1.25 | 7.20e-13 | 7.03e-14 | 1.45e-14 | 2.16e-10 | 4.53e-14 | 8.06e-14 |
| | 1.50 | 4.44e-15 | 2.22e-16 | 0.00e+00 | 1.07e-14 | 1.55e-15 | 1.04e-19 |
| | 2.00 | 8.88e-16 | 2.78e-16 | 6.94e-18 | 7.11e-15 | 1.55e-15 | 1.01e-34 |
| `stress-52` ($m=52, \sigma=0.45$) | 1.00 | 8.86e-07 | 3.83e-08 | 1.17e-09 | 7.89e-05 | 7.87e-08 | 5.35e-09 |
| | 1.25 | 1.32e-11 | 3.62e-13 | 2.81e-15 | 1.79e-09 | 1.30e-13 | 8.06e-14 |
| | 1.50 | 3.55e-15 | 2.22e-16 | 2.60e-17 | 4.97e-14 | 5.33e-15 | 1.04e-19 |
| | 2.00 | 3.55e-15 | 5.55e-17 | 0.00e+00 | 0.00e+00 | 4.88e-15 | 1.01e-34 |
| `large-s` ($m=2, \sigma=1, T=5, s=1.581$) | 1.00 | 4.79e-05 | 5.47e-06 | 6.54e-09 | 1.40e-03 | 5.35e-09 | 5.35e-09 |
| | 1.25 | 1.08e-05 | 1.29e-07 | 1.76e-09 | 1.28e-04 | 8.06e-14 | 8.06e-14 |
| | 1.50 | 4.12e-08 | 2.60e-09 | 4.40e-11 | 1.19e-06 | 2.22e-16 | 1.04e-19 |
| | 2.00 | 2.25e-11 | 2.71e-12 | 3.62e-14 | 6.78e-10 | 0.00e+00 | 1.01e-34 |

**Takeaway:**
- On normal `asian_cases()` (small $s_k$), `mass_error` tracks $2(m-1)\exp(-2\pi^2\rho^2)$ closely (`9.8e-9` for `monthly`, `7.9e-8` for `stress-52` at $\rho=1.0$), and `dVega` is $\sim 10^2$–$10^3\times$ larger than `dPrice` because the $(z^2-1)/\sigma$ factor multiplies the Fourier transform by $(2\pi\rho)^2/\sigma$. By $\rho=1.5$ all normal cases hit float64 rounding floor ($\sim 10^{-15}$).
- On `large-s` ($s=1.581$), `mass_error` matches $2\exp(-2\pi^2\rho^2)$ to 4 significant digits (`5.351e-9` at $\rho=1.0$, `8.060e-14` at $\rho=1.25$), while `dPrice` and `dVega` decay only as $\exp(-2\pi^2\rho/s)$ because of the $\pm i\pi$ branch points of $\log(1+e^u)$, needing $\rho \ge 2.5$–$3.0$ to reach rounding floor.

---

## 3. Stage 2: Independent Computation (`benchmarks/verify_references.py`, `results/verify-references-v1/stage2_convolution.json`)

Post-merge with `study/error-vs-time`, `mcpricing/convolution.py` includes the branch-point step cap (`min(sds.min(), 1.0)/points_per_sd`) and includes `gamma` in `refinement`.

We implemented a completely independent pricer from scratch sharing no code or change of variables with `convolution.py`: backward value-function induction in the Večeř (2001) linear ratio state $z_k = (K - A_k)/S_{t_k}$ under the stock numéraire, starting from the exact closed-form Black formula $V_{m-1}(z)$, interpolating $V_k(z)$ with cubic splines on an adaptive $\log z$ grid ($N = 800$), integrating with 64/96-point Gauss–Legendre (and `scipy.integrate.quad` for $m = 2$), and differentiating numerically for delta, gamma, and vega.

Across all **26 prespecified cases** (the 6 `workbench.asian_cases()`, $\sigma \in [0.02, 1.0]$, $T \in [1\text{w}, 5\text{y}]$, $m \in [1, 252]$, uneven gaps `1d+1y`, `1d+2d+1y`, `0.5y+1d+0.5y`, strikes $K \in [40, 200]$, negative rates $r = -0.05$, large dividends $q = 0.15$):
- **Price agreement:** $8.9\times 10^{-16}$–$1.0\times 10^{-12}$ for $m \le 2$; $9.4\times 10^{-13}$–$1.1\times 10^{-7}$ for $m \in [3, 20]$; $4.2\times 10^{-7}$ for $m = 52$; $1.35\times 10^{-6}$ for $m = 252$ (limited by our cubic-spline interpolation; `convolution.py` own refinement $\le 1.4\times 10^{-13}$ on every case).
- **Delta, Gamma, Vega agreement:** $|\Delta\text{Delta}| \le 2.4\times 10^{-6}$, $|\Delta\text{Gamma}| \le 1.5\times 10^{-6}$, $|\Delta\text{Vega}| \le 1.25\times 10^{-5}$ across all 26 cases.
- **Operating limits:** No accuracy defects remain after the `study/error-vs-time` fixes (even at $\sigma = 2.0, T = 5.0$: `N = 373`, `ref = 0.0`, `mass_error = 2.2e-16`). Complexity grows as $O(m (T/\Delta t_{\min}))$ on extreme uneven gaps (`uneven-1d-5y-m6`: `N = 3,871`, 1.9 s; `uneven-1h-1y-m3`: `N = 8,456`, 2.6 s). Passing an unvalidated fixing at $t_1 = 0$ divides by zero (`step = 0`) and raises `OverflowError`.
