# Independent Verification of `mcpricing/heston.py`

## 1. Independent Derivations (written before reading `mcpricing/heston.py`)

### 1.1 Heston Model and Single-Interval Affine Transform
Under $\mathbb{Q}$ with $X_t = \log S_t$:
$$dX_t = \left(r - q - \frac{1}{2}v_t\right)dt + \sqrt{v_t}\,dW_t^{(1)}, \qquad dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^{(2)}, \qquad d\langle W^{(1)}, W^{(2)}\rangle_t = \rho\,dt.$$
For $f(t, x, v) = \mathbb{E}_t[\exp(s X_T + w v_T)] = \exp(s x + C(\tau) + D(\tau) v)$ ($\tau = T - t$), the Kolmogorov backward PDE gives:
$$C'(\tau) = (r - q)s + \kappa\theta D(\tau), \quad C(0) = 0,$$
$$D'(\tau) = \frac{1}{2}\xi^2 D(\tau)^2 + (\rho\xi s - \kappa) D(\tau) + \frac{1}{2}s(s - 1), \quad D(0) = w.$$

### 1.2 Branch-Cut-Safe Riccati Solution (Albrecher et al. 2007)
Set $\beta = \kappa - \rho\xi s$, $\alpha = \frac{1}{2}s(s-1)$, and $\gamma = \sqrt{\beta^2 - \xi^2 s(s-1)}$ with $\operatorname{Re}(\gamma) \ge 0$. The quadratic roots are $r_\pm = (\beta \pm \gamma)/\xi^2$. With $g = \frac{r_- - w}{r_+ - w} = \frac{\beta - \gamma - \xi^2 w}{\beta + \gamma - \xi^2 w}$,
$$D(\tau) = \frac{r_- - r_+ g e^{-\gamma\tau}}{1 - g e^{-\gamma\tau}} = r_- - \frac{2\gamma}{\xi^2}\frac{g e^{-\gamma\tau}}{1 - g e^{-\gamma\tau}},$$
$$C(\tau) = (r - q)s\tau + \kappa\theta\left[r_-\tau - \frac{2}{\xi^2}\log\!\left(\frac{1 - g e^{-\gamma\tau}}{1 - g}\right)\right].$$
Equivalently, cancelling $r_+ - w$ removes any removable pole when $w = r_+$:
$$A(\tau) = \frac{1 - g e^{-\gamma\tau}}{1 - g} = \frac{1 + e^{-\gamma\tau}}{2} + \frac{\beta - \xi^2 w}{2\gamma}(1 - e^{-\gamma\tau}),$$
$$D(\tau) = \frac{w\left[\gamma(1+e^{-\gamma\tau}) - \beta(1-e^{-\gamma\tau})\right] + 2\alpha(1-e^{-\gamma\tau})}{2\gamma\, A(\tau)}, \qquad C(\tau) = (r-q)s\tau + \kappa\theta\left[\frac{\beta-\gamma}{\xi^2}\tau - \frac{2}{\xi^2}\log A(\tau)\right].$$
Because $\operatorname{Re}(\gamma) > 0$, $e^{-\gamma\tau}$ decays rather than grows, preventing the Heston (1993) "little trap" branch-cut crossing of $\log$ for $w = 0$. When $w \neq 0$ (the multi-step geometric Asian recursion below), one must still verify that $A(\tau)$ does not wind around $0$ across $(-\infty, 0]$ on any step.

### 1.3 Discrete Geometric Asian Characteristic Function
For fixings $0 = t_0 < t_1 < \dots < t_m = T$ with $\Delta t_k = t_k - t_{k-1}$ and $G = (\prod_{k=1}^m S_{t_k})^{1/m}$,
$$\log G = X_0 + \sum_{k=1}^m \frac{m - k + 1}{m}(X_{t_k} - X_{t_{k-1}}).$$
Setting $s_k = \frac{m - k + 1}{m} s$, $C_m = 0$, $D_m = 0$, and iterating the single-interval Riccati map backward from $k = m$ down to $1$ with $(s_k, w = D_k, \tau = \Delta t_k)$ produces:
$$\psi(s) = \mathbb{E}[e^{s \log G}] = \exp\!\left(s \log S_0 + C_0 + D_0 v_0\right).$$
(If $t_1 = 0$ is included as a fixing, then $s_1 = s$ is over $\Delta t_1 = 0$ and the remaining $m-1$ intervals carry weights $\frac{m-k}{m}s$.)

### 1.4 Fourier Pricing Formula (Lewis 2001)
On the strip $\operatorname{Im}(z) = -1/2$ (where $\mathbb{E}[e^{Y/2}] \le \sqrt{\mathbb{E}[e^Y]} < \infty$ always exists, avoiding moment explosion), with $\phi(u) = \mathbb{E}[e^{iu Y}]$ and $k = \log K$:
$$P = e^{-rT}\!\left(K - \frac{\sqrt{K}}{\pi}\int_0^\infty \operatorname{Re}\!\left(\frac{e^{-i u k}\,\phi(u - i/2)}{u^2 + 1/4}\right) du\right),$$
and $C = P + e^{-rT}(F - K)$ with $F = \phi(-i)$.

---

## 2. Comparison with `mcpricing/heston.py` and Stage 4 Verification Results

### 2.1 Code Comparison (read after Section 1)
- **Affine ODEs and backward recursion:** Exact match with Section 1.1–1.3 (`a` = $s$, `b` = $w$, `d` = $\gamma$, `low`/`high` = $r_\mp$, weights $(m-k)/m$ for $k = m-1, \dots, 0$).
- **Branch-cut guard in `_riccati`:** Uses the Albrecher et al. (2007) $e^{-d\tau}$ form with a clever dual guard: if $|g| < 1$ both $1 - g e^{-d\tau}$ and $1 - g$ stay in $\{\operatorname{Re} > 0\}$, so `log1p(-g*decay) - log1p(-g)` is continuous; otherwise if $2|gd|\tau \le |1 - g|$ then $|R(s) - 1| \le 1/2$ for $s \in [0, \tau]$, so `log1p(g*(1-decay)/(1-g))` is continuous; if neither holds, it recursively halves $\tau$ using the semigroup property.
- **Lewis integral (`_invert`):** Uses $z = 1/2 + i u$ (matching Section 1.4), step $h = 0.08$ refined to $0.04$, and exact analytic spot differentiation $\partial_{S_0}(S_0^{1/2+iu}) = \frac{1/2+iu}{S_0} S_0^{1/2+iu}$ for delta.
- **Two genuine edge-case defects / limits found:**
  1. **Coalescing roots (`d == 0`) gives `NaN`:** When real $z$ hits the discriminant boundary $(\kappa - \rho\xi a)^2 = \xi^2(a^2 - a)$ (so `d == 0`, `low == high`, `g == 1`), `2*|g*d|*tau <= |1 - g|` evaluates `0 <= 0` (`True`), and lines 82 & 85 divide `0/0`, returning `nan+nanj`. Verified at $\kappa=1, \xi=0.5, \rho=0, a = (1+\sqrt{17})/2 \approx 2.56155$: `log_geometric_transform` returns `nan+nanj`, whereas the true value is `1.1740168608`. This cannot occur on the pricing line $z = 1/2 + iu$, but can occur if `log_geometric_transform` is queried on the real axis (e.g., moment checks).
  2. **Fourier truncation failure at $v_0 = 0$ with extreme Feller violation / short maturity:** `Heston.__post_init__` permits `v0 = 0.0`. At $v_0 = 0, \kappa = 0.5, \theta = 0.02, \xi = 1.5, \rho = -0.9, T = 30/365$ (Feller ratio $0.0089$), the transform decays only as $\exp(-\kappa\theta T\sqrt{1-\rho^2}\,u/\xi) \approx \exp(-2.4\times 10^{-4} u)$, exceeding the $2^{20}$-point cap and raising `ArithmeticError`.
  3. **`refinement` checks price only** (not `delta`), and `tail=1e-16` is refined to `1e-18`.

### 2.2 Quantitative Verification (`benchmarks/verify_heston.py`, saved in `results/verify-references-v1/stage4_heston.json`)
- **Characteristic function & branch cuts:** Across all 23 grid cases (Feller ratios $0.005$ to $1.78$, maturities 7 days to 20 years, $\rho \in [-0.99, -0.6]$, $m \in \{1, 2, 10, 12, 20, 52\}$, uneven gaps, negative $r$, large $q$), `log_geometric_transform(0.5 + iu)` matches the independent pole-free Riccati implementation to $\le 1.9\times 10^{-15}$ for $u \in [0, 80]$ with zero branch-cut jumps. On the pricing line $z = 1/2 + iu$, `_riccati` never even needed interval halving on the grid.
- **European puts ($m = 1$, 11 converging cases including Feller = $0.005$, $T = 20\text{y}$, $\rho = -0.99$, $T = 7\text{d}$):** Agrees with QuantLib `AnalyticHestonEngine` to $7.1\times 10^{-15}$–$4.0\times 10^{-13}$ (price) and $5.8\times 10^{-10}$–$5.1\times 10^{-7}$ (central-FD delta), and with independent `scipy.integrate.quad` to $1.4\times 10^{-14}$–$3.3\times 10^{-11}$.
- **Discrete geometric Asian puts ($m = 2$ to $52$, 10 cases):** Agrees with independent `scipy.integrate.quad` to $0.0$–$2.8\times 10^{-12}$ across all 10 cases (including 20y maturity, $\rho = -0.99$, Feller $= 0.04$, 1d+1y uneven gap). Against QuantLib `AnalyticDiscreteGeometricAveragePriceAsianHestonEngine`, differences are $1.4\times 10^{-6}$–$1.57\times 10^{-5}$; a `xiRightLimit` sweep (`100` to `1000`) shows QuantLib's discrepancy scales linearly as $-4.744\times 10^{-9}\cdot\text{xiRightLimit}$ (a QuantLib internal quadrature/cutoff error, not an error in `heston.py`).
- **Brute-force fine-step full-truncation Euler MC** (25,000 antithetic pairs, $\Delta t \le 1/1000$ yr, seed `20261225`, 6 cases spanning Feller ok/violated, $T=10\text{y}$, $\rho=-0.95$, European & Asian): all 6 agree within $|z| \le 1.04$ standard errors (`z = -1.04` to `-0.21`).
