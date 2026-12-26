# Independent Verification of `mcpricing/heston_asian_reference.py`

## 1. Independent Derivations (written before reading `mcpricing/heston_asian_reference.py` or `docs/REFERENCE_PRICES.md` §3)

### 1.1 Log-Return Decomposition and Change of Measure Removing Integrated Variance
On an interval of length $\Delta > 0$ with $v_0 = u \ge 0$, $v_\Delta = v \ge 0$, and $I_\Delta = \int_0^\Delta v_t\,dt$, eliminating $\int_0^\Delta \sqrt{v_t}\,dW_t^{(2)} = \frac{1}{\xi}(v - u - \kappa\theta\Delta + \kappa I_\Delta)$ from the Heston log-return SDE gives:
$$\Delta X = (r - q)\Delta + \frac{\rho}{\xi}(v - u - \kappa\theta\Delta) + \left(\frac{\kappa\rho}{\xi} - \frac{1}{2}\right) I_\Delta + \sqrt{1 - \rho^2}\int_0^\Delta \sqrt{v_t}\,dW_t^{\perp}.$$
Conditioning on the variance path yields, for $z \in \mathbb{C}$,
$$\mathbb{E}\!\left[e^{z \Delta X}\,\delta(v_\Delta - v) \mid v_0 = u\right] = \exp\!\left(z(r - q)\Delta + \frac{\rho z}{\xi}(v - u - \kappa\theta\Delta)\right) \mathbb{E}\!\left[e^{-\lambda(z) I_\Delta}\,\delta(v_\Delta - v) \mid v_0 = u\right],$$
where $\lambda(z) = \frac{1}{2}z - \frac{\kappa\rho}{\xi}z - \frac{1}{2}(1 - \rho^2)z^2$.

Define the Girsanov measure change $d\tilde{W}_t = dW_t^{(2)} + \frac{\gamma - \kappa}{\xi}\sqrt{v_t}\,dt$. Under $\tilde{\mathbb{Q}}$, $dv_t = (\kappa\theta - \gamma v_t)\,dt + \xi\sqrt{v_t}\,d\tilde{W}_t$ remains a CIR process with the same $\kappa\theta$, $\xi$, and Bessel order $\nu = \frac{2\kappa\theta}{\xi^2} - 1$, but mean-reversion rate $\gamma$. Substituting $\int_0^\Delta \sqrt{v_t}\,dW_t^{(2)}$ into the Radon–Nikodym derivative yields
$$\frac{d\tilde{\mathbb{Q}}}{d\mathbb{Q}} = \exp\!\left(-\frac{\gamma - \kappa}{\xi^2}(v_\Delta - v_0 - \kappa\theta\Delta) - \frac{\gamma^2 - \kappa^2}{2\xi^2} I_\Delta\right).$$
Choosing $\gamma^2 = \kappa^2 + 2\xi^2\lambda(z) = (\kappa - \rho\xi z)^2 - \xi^2(z^2 - z)$ (the same discriminant as in `heston.py`) cancels $e^{-\lambda(z) I_\Delta}$ identically, leaving $\exp\left(\frac{\gamma - \kappa}{\xi^2}(v - u - \kappa\theta\Delta)\right)\tilde{p}_{\mathrm{CIR},\,\gamma}(v \mid u)$.

### 1.2 Restricted Transform with Modified Bessel Function
Using $\tilde{p}_{\mathrm{CIR},\,\gamma}(v \mid u) = c_\gamma e^{-c_\gamma(u e^{-\gamma\Delta} + v)}(v/(u e^{-\gamma\Delta}))^{\nu/2} I_\nu(2 c_\gamma\sqrt{u v e^{-\gamma\Delta}})$ with $c_\gamma = \frac{2\gamma}{\xi^2(1 - e^{-\gamma\Delta})}$, simplifying with $\beta = \kappa - \rho\xi z$ and $\nu = \frac{2\kappa\theta}{\xi^2} - 1$ gives the Pitman–Yor / Broadie–Kaya restricted transform:
$$\mathcal{K}(z; u, v) = \exp\!\left(z(r - q)\Delta - \frac{\beta}{\xi^2}(v - u - \kappa\theta\Delta)\right) \cdot a_\gamma \left(\frac{v}{u}\right)^{\nu/2} \exp\!\left(-\frac{\gamma}{\xi^2}\coth\!\left(\frac{\gamma\Delta}{2}\right)(u + v)\right) I_\nu\!\left(2 a_\gamma \sqrt{u v}\right),$$
where $a_\gamma = \frac{\gamma}{\xi^2\sinh(\gamma\Delta/2)}$. Integrating $\mathcal{K}(z; u, v)$ over $v \in (0, \infty)$ must recover the single-interval affine transform $\exp(A(\Delta; z, 0) + D(\Delta; z, 0) u)$ of `heston.py` (and integrating against $e^{b v}$ gives $\exp(A(\Delta; z, b) + D(\Delta; z, b) u)$).

### 1.3 Choice of Root for $\gamma$ and Numerical Scaling
In $\mathcal{K}(z; u, v)$, $a_\gamma = \frac{\gamma}{\xi^2\sinh(\gamma\Delta/2)}$, $\gamma\coth(\gamma\Delta/2)$, and $w^{-\nu} I_\nu(w)$ are all **even** functions of $\gamma$, so $\mathcal{K}(z; u, v)$ depends only on $\gamma^2$ and is mathematically independent of the sign of $\gamma$ (no branch cut in $z$). Numerically, choosing the principal square root $\operatorname{Re}(\gamma) \ge 0$ keeps $e^{-\gamma\Delta}$ bounded (avoiding overflow in $\sinh, \coth$). When scaling $I_\nu(w)$ via `ive(nu, w)` $= e^{-|\operatorname{Re}(w)|} I_\nu(w)$, the exponent must add $+|\operatorname{Re}(w)|$ (not $+w$ blindly, since $\operatorname{Re}(w)$ can turn negative when $\operatorname{Im}(\gamma\Delta/2)$ crosses $\pi/2$).

### 1.4 Behaviour Near Zero Variance
Using $I_\nu(w) = \frac{(w/2)^\nu}{\Gamma(\nu+1)}(1 + O(w^2))$ as $w = 2 a_\gamma \sqrt{u v} \to 0$:
$$\left(\frac{v}{u}\right)^{\nu/2} I_\nu(2 a_\gamma\sqrt{u v}) = \frac{a_\gamma^\nu}{\Gamma(\nu+1)} v^\nu (1 + O(u v)).$$
- **As $u \to 0^+$ (fixed $v > 0$):** the $u^{\pm\nu/2}$ factors cancel, leaving a smooth finite limit proportional to $a_\gamma^{\nu+1} v^\nu / \Gamma(\nu+1)$ (which must be evaluated without dividing by $u = 0$).
- **As $v \to 0^+$ (fixed $u > 0$):** $\mathcal{K}(z; u, v) \propto v^\nu = v^{2\kappa\theta/\xi^2 - 1}$. When Feller is violated ($2\kappa\theta/\xi^2 < 1$, i.e. $-1 < \nu < 0$), the kernel has an integrable power-law singularity $v^\nu \to \infty$ at $v = 0$. Any variance quadrature grid must resolve $v^\nu\,dv$ near $v = 0$ (e.g., via $v = s^p$ or $\log v$ or generalized Gauss–Laguerre), and becomes severely stressed as $\nu + 1 = 2\kappa\theta/\xi^2 \to 0^+$ (e.g. $< 0.04$) where $v^{\nu+1}$ approaches a point mass at $0$, or as $\nu + 1 \gg 1$ (e.g. $> 10$) where $v^\nu$ concentrates sharply around $\theta$ and $\Gamma(\nu+1)$ grows rapidly.

### 1.5 Why Fading the Transform Between Half the Cut-Off and the Cut-Off Does Not Change the Price
In Fourier-based backward recursion on a spatial step $h$ (Nyquist frequency $\Omega = \pi/h$), multiplying the Fourier transform by a smooth taper $W(\omega)$ equal to $1$ on $|\omega| \le \Omega/2$ and fading smoothly to $0$ at $|\omega| = \Omega$:
1. Suppresses Gibbs ringing from a hard spectral truncation (especially at small variance nodes $u, v \approx 0$ where the single-step kernel decays slowly in $\omega$);
2. Leaves the price unchanged up to tolerance **provided** the grid step $h$ is fine enough that the true integrand (the product of the transform with the smooth value/density transform) is already negligible on $|\omega| \ge \Omega/2$. If $\Omega/2$ is too small relative to the bandwidth (e.g. very short 1-day gaps or tiny variance), the taper damps genuine signal and introduces a smoothing bias.

---

## 2. Code Audit, Verification Results, Failure Limits, and Case D Investigation

### 2.1 Code Comparison (`mcpricing/heston_asian_reference.py`)
- **`_partial_transform`:** Exact match with Section 1.1–1.4. Divides out $w^\nu$ analytically so the Gauss–Jacobi quadrature in $y = \sqrt{w}$ ($w^\nu dw = 2 y^{2\nu+1} dy$) handles the $w^\nu$ singularity at $w = 0$ exactly. Flips `x` to `x.real >= 0` (valid because $I_\nu(x)/x^\nu$ is even), uses `ive(nu, safe)` with `+np.abs(safe.real)`, and handles $|x| < 10^{-6}$ via $-\log\Gamma(\nu+1)$.
- **Smooth taper `_taper`:** Infinitely smooth $C^\infty$ bump equal to $1$ on $s \le \text{frequency}/2$ and fading to $0$ at `frequency`, eliminating Gibbs ringing at the spatial boundaries of $L_k$.
- **Real defect found — default `variance_max` truncates the variance tail when $2\kappa\theta/\xi^2 \gg 1$:**
  Line 88 sets `variance_max = max(v0, theta) + 32 * xi**2 / (2 * kappa)`. The stationary Gamma law has mean $\theta$ and standard deviation $\sigma_{\mathrm{stat}} = \sqrt{\theta \xi^2/(2\kappa)} = \theta/\sqrt{\text{feller}}$, so `32 * xi**2 / (2 * kappa)` is only $32 / \sqrt{\text{feller}}$ standard deviations above $\theta$!
  - At `feller = 40` ($\kappa = 4, \theta = 0.04, \xi = 0.0894$): default `variance_max = 0.072` ($5.1\sigma_{\mathrm{stat}}$) produces `P = 4.046238` (`mass_err = 9.4e-5`), off by **`+0.00716`** regardless of increasing `variance_nodes` from 48 to 128! Raising `variance_max` to `0.10`–`0.15` restores `P = 4.03907718` (`mass_err = 2.2e-12`), matching exact-scheme smoothed split `4.03907270 ± 1.30e-5` ($z = 0.34$).
  - At `feller = 100` ($\kappa = 5, \theta = 0.04, \xi = 0.0632$): default `variance_max = 0.0528` ($3.2\sigma_{\mathrm{stat}}$) produces **`P = 5.014073`** (`mass_err = 1.17e-2`) — wrong by **`+0.974` (+24%)**! Raising `variance_max = 0.15` gives `4.039732` (`mass_err = 5.6e-9`).
  - **Root-cause fix:** add a standard-deviation term, e.g. `max(v0, theta) + (10*math.sqrt(feller) + 32) * xi**2 / (2*kappa)`.

### 2.2 Verification Results (`benchmarks/verify_heston_asian.py`, `results/verify-references-v1/stage5_heston_asian.json`)
1. **Restricted transform `_partial_transform` integrated over end variance $w$ vs `heston._riccati`** (6 complex $z$, 3 initial variances $u$, both $b = 0$ and $b = -2$):
   - Case A (`feller = 1.78`): max error $9.7\times 10^{-15}$–$1.2\times 10^{-14}$.
   - Case B (`feller = 0.38`): max error $4.9\times 10^{-13}$.
   - Case C (`feller = 0.04`): max error $2.6\times 10^{-11}$–$3.4\times 10^{-11}$.
2. **Restricted transform integrated over 3 variance bins vs 160,000-path fine-step Euler MC** ($z = 0, 0.5+2i, 5i$, $\tau = 0.25$): all 9 bin comparisons (real and imaginary) agree within $|z| \le 1.65$.
3. **Independent pricing of Cases A and B (zero shared code: full-truncation Euler with 60 substeps/month, 40,000 antithetic pairs, independent Stage 4 unit geometric CV):**
   - Case A ($K = 80, 100, 120$): `z = -0.02, -0.59, -0.35` (SE `0.0009`–`0.0012`).
   - Case B ($K = 80, 100, 120$): `z = +0.30, +1.37, +1.41` (SE `0.0013`–`0.0015`).
   - Recorded prices in `results/heston-reference-v1/FINDINGS.md` are independently confirmed to 3–4 decimals.

### 2.3 Failure Regimes and Operating Limits
- **1-day gaps (`m = 5` daily fixings):** Default (`frequency=800, variance_nodes=48`) fails catastrophically: `P = -28.919` (`mass_err = 0.299`, true `0.72703`). Even refined (`1600, 96`) it is still off by `-0.00216` (`P = 0.72487`, `mass_err = 2.1e-5`) because a 1-day CIR transition peak in $w$ is far narrower than the Gauss–Jacobi spacing.
- **252 daily fixings (`frequency=400, variance_nodes=48`):** Diverges exponentially to `P = -5.50e15` (`mass_err = 7.68e13`).
- **Very uneven gaps (`[1/365, 1.0]`):** Default gives `P = -5.169` (`mass_err = 0.090`, true `3.1575`); refined (`1600, 96`) still errs by `-0.0216` (`P = 3.1359`, `mass_err = 2.3e-4`).
- **High Feller ratio ($> 10$):** Default `variance_max` truncates the stationary variance tail (`feller = 40`: error `+0.0072`; `feller = 100`: error `+0.974`), fixable by supplying a larger `variance_max`.
- **Low Feller ratio ($< 0.04$, monthly fixings):** Surprisingly robust! At `feller = 0.02` (`P = 3.212590`) and `feller = 0.01` (`P = 3.116439`), prices stay unchanged to 6+ digits when doubling `frequency` to 1600 or `variance_nodes` to 96, and agree with exact-scheme smoothed split (`3.212574 ± 1.8e-5` and `3.116425 ± 1.8e-5`) within $< 1\sigma$.
- **$\rho$ near $-1$ (`rho = -0.95, -0.99`, `feller = 1.0`, monthly):** Clean (`mass_err = 3.6e-14`, within $1.7\sigma$ of MC).

### 2.4 Case D vs. Zeng & Kwok (2013) Table 4
Using exact strike scaling for $t = 0$ fixings and direct evaluation for shifted schedules, we tested five fixing-date conventions for Case D ($T = 10$ yr, $r = 0.03$, call prices by parity, minus Zeng & Kwok quoted values `{60: 42.5990, 80: 29.3698, 100: 18.2360, 120: 10.0565, 140: 4.9609}`):

| Convention | $K = 60$ | $K = 80$ | $K = 100$ | $K = 120$ | $K = 140$ |
|---|---:|---:|---:|---:|---:|
| 120 dates $k/12$ ($k = 1\dots 120$) | `-0.0124` | `-0.0148` | `+0.0006` | `+0.0024` | `-0.0117` |
| 121 dates $k/12$ ($k = 0\dots 120$, incl. $t = 0$) | `-0.1337` | `-0.1553` | `-0.1502` | `-0.1351` | `-0.1143` |
| 120 dates $k/12$ ($k = 0\dots 119$, paid at $T = 10$) | `-0.2522` | `-0.2815` | `-0.2812` | `-0.2560` | `-0.2072` |
| 120 dates $10k/119$ ($k = 0\dots 119$) | `-0.1337` | `-0.1553` | `-0.1502` | `-0.1351` | `-0.1143` |
| 120 midpoints $(k-0.5)/12$ ($k = 1\dots 120$) | `-0.1324` | `-0.1482` | `-0.1403` | `-0.1269` | `-0.1098` |

**Conclusion:** A different fixing-date convention does **NOT** explain the `0.015` difference — every alternative shifts calls down by `0.11`–`0.28` across all strikes (10–20× worse!). Meanwhile, exact-scheme smoothed split (`price_heston_asian`, 16,384 paths, 2 steps/month) gives calls `42.5892, 29.3580, 18.2384, 10.0597, 4.9493` (SE `0.0006`–`0.0025`), matching `heston_asian_reference.py` (`42.5866, 29.3550, 18.2366, 10.0589, 4.9492`) within $\le 1.5\sigma$ at all five strikes and ruling out Zeng & Kwok's `42.5990, 29.3698, 4.9609` by $4$–$18\sigma$. The non-monotonic difference (`-0.012, -0.015, +0.001, +0.002, -0.012`) points to approximation/truncation error in the Zeng & Kwok (2013) Table 4 values quoted in QuantLib's test suite rather than a date-convention mismatch or a bug in `heston_asian_reference.py`.

### 2.5 Sceptical Check of Commit `5eb6ec4` (`benchmarks/verify_fix_5eb6ec4.py`, `results/verify-references-v1/stage5_fix_check.json`)
- **Birgé (2001) Lemma 8.1 and CIR variance bound:** Both hold rigorously for **all fractional degrees of freedom** $\delta = 4\kappa\theta/\xi^2 > 0$. The exact CGF of $Y \sim \chi'^2_\delta(\lambda)$ is $-\frac{\delta}{2}\log(1-2s) + \frac{\lambda s}{1-2s}$ for all real $\delta > 0$, giving sub-gamma parameters $\nu_Y = 2\delta + 4\lambda = \operatorname{Var}(Y)$ and $b_Y = 2$. Scaling by $c_t = \frac{1-x}{2}\,\text{scale}$ ($x = e^{-\kappa t}$, $\text{scale} = \frac{\xi^2}{2\kappa}$) yields $\operatorname{Var}(v_t) = [2 v_0 x(1-x) + \theta(1-x)^2]\,\text{scale} \le (v_0/2 + \theta)\,\text{scale}$ and $b_{v_t} = (1-x)\,\text{scale} \le \text{scale}$, so $\mathbb{P}^{\mathbb{Q}}(v_t > \text{variance\_max}) \le e^{-t}$ is exact under the pricing measure $\mathbb{Q}$.
- **Verified fixes:** Default settings now pass `feller = 40` (`vmax = 0.134`, `P = 4.039077`, `mass = 2.4e-12`, `fwd = 3.2e-12`) and `feller = 100` (`vmax = 0.092`, `P = 4.039732`, `mass = 2.4e-12`, `fwd = 3.1e-12`). All three broken short-gap cases (`daily-5`, `uneven-1d-1y`, `daily-252`) now raise `ArithmeticError` instead of returning garbage. `predicted_gains` now raises `ValueError` on all four strong-carry cases ($r = 0.20, T = 5, \sigma \le 0.05$).
- **Remaining gap found — positive $\rho$ with large $\xi$ (forward measure tilt) and high $v_0 \gg \theta$ (`half_range`):**
  - Under the stock-tilted forward measure $\mathbb{Q}^S$ (tested by `forward_error`), the variance mean-reversion speed shifts from $\kappa$ to $\tilde{\kappa} = \kappa - \rho\xi$. For $\rho = +0.8, \kappa = 1.0, \theta = 0.04$: at $\xi = 0.9$ ($\tilde{\kappa} = 0.28$), default settings raise with `mass = 3.9e-9` but `fwd = 3.9e-6` (1y) and `mass = 3.3e-7`, `fwd = 3.8e-4` (2y); at $\xi = 1.5$ ($\tilde{\kappa} = -0.20 < 0$), `fwd = 1.6e-4` (and even with `variance_max=100, variance_nodes=96, half_range=4.5`, `fwd = 1.7e-5` because `half_range` also truncates the $e^{L_k}$-weighted right tail). The refusal message blames only `variance_nodes`, `frequency`, and fixing spacing, omitting `variance_max` and `half_range`.
  - For $v_0 = 1.0 \gg \theta = 0.04$, `_variance_range` (`2.602`) is sufficient once `half_range` is widened to `5.0` (`mass = 5.8e-11`, `fwd = 2.2e-10`), whereas default `half_range = 3.0` raises (`mass = 6.0e-6`).
