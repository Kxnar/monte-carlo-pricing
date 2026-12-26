# Independent Verification of Closed-Form Geometric Asian Price and Greeks (`mcpricing/asian.py` and `mcpricing/portfolio.py`)

## 1. Independent Derivations (written before reading `mcpricing/asian.py` or `mcpricing/portfolio.py`)

Under GBM with spot $S_0 > 0$, rate $r$, dividend yield $q$, volatility $\sigma > 0$, and fixings $0 < t_1 < \dots < t_m = T$:
$$\bar{t} = \frac{1}{m}\sum_{k=1}^m t_k, \qquad \tau_G = \frac{1}{m^2}\sum_{j=1}^m\sum_{k=1}^m \min(t_j, t_k) = \frac{1}{m^2}\sum_{k=1}^m (2(m - k) + 1) t_k.$$
Then $\log(G/S_0) \sim \mathcal{N}(\mu_G, \sigma_G^2)$ with $\mu_G = (r - q - \frac{1}{2}\sigma^2)\bar{t}$ and $\sigma_G = \sigma\sqrt{\tau_G}$. The forward of $G$ is
$$F_G = \mathbb{E}[G] = S_0 e^{b_G}, \qquad b_G = (r - q)\bar{t} - \frac{1}{2}\sigma^2(\bar{t} - \tau_G).$$
With $d_1 = \frac{\log(F_G/K) + \frac{1}{2}\sigma_G^2}{\sigma_G}$ and $d_2 = d_1 - \sigma_G = \frac{\log(S_0/K) + \mu_G}{\sigma_G}$:
- **Put price:** $P_G = e^{-rT}\left[K\Phi(-d_2) - F_G\Phi(-d_1)\right]$ (call: $C_G = e^{-rT}[F_G\Phi(d_1) - K\Phi(d_2)]$).
- **Put delta:** $\Delta_G = \frac{\partial P_G}{\partial S_0} = -e^{-rT} e^{b_G}\Phi(-d_1)$ (call: $+e^{-rT} e^{b_G}\Phi(d_1)$).
- **Gamma (put or call):** $\Gamma_G = \frac{\partial^2 P_G}{\partial S_0^2} = e^{-rT}\frac{e^{b_G}\phi(d_1)}{S_0\sigma\sqrt{\tau_G}}$.
- **Put vega (including the $\partial_\sigma F_G = -\sigma(\bar{t} - \tau_G) F_G$ convexity term):**
  $$\mathcal{V}_G^{\text{put}} = e^{-rT} F_G\left[\phi(d_1)\sqrt{\tau_G} + \sigma(\bar{t} - \tau_G)\Phi(-d_1)\right]$$
  (call: $e^{-rT} F_G\left[\phi(d_1)\sqrt{\tau_G} - \sigma(\bar{t} - \tau_G)\Phi(d_1)\right]$).
- **Put rho:** $\rho_G^{\text{put}} = -T P_G - e^{-rT}\bar{t} F_G\Phi(-d_1)$.

---

## 2. Code Comparison and Quadrature Verification (`benchmarks/verify_geometric_asian.py`, `results/verify-references-v1/stage3_geometric_asian.json`)

- **`mcpricing/asian.py` (`geometric_put`):** Matches Section 1 identically (`a = times.mean()`, `b = dot(times, 2m - 2j - 1)/m^2`, `d1`, `d2`, and discounted Black formula). Assumes strictly increasing `fixing_times` (enforced by `AsianPut`).
- **`mcpricing/portfolio.py` (`geometric_put_greeks` and pathwise Greeks in `_values`):** Matches Section 1 identically, including the convexity vega term `-sigma * (b - a) * cdf = +sigma * (t_bar - tau_G) * Phi(-d_1)` from $\partial_\sigma F_G$. Pathwise delta and vega in `_values` also match exactly.
- **High-precision `scipy.integrate.quad` check** across all 26 Stage 2 grid cases (the 6 `workbench.asian_cases()`, $\sigma \in [0.02, 1.0]$, $T \in [1\text{w}, 5\text{y}]$, $m \in [1, 252]$, uneven gaps, far OTM/ITM strikes, negative rates, large dividends):
  - Max $|\Delta\text{Price}| = 3.55\times 10^{-14}$
  - Max $|\Delta\text{Delta}| = 3.33\times 10^{-16}$
  - Max $|\Delta\text{Vega}| = 2.13\times 10^{-14}$
  - Confirmed to 14–16 digits with zero defects found.
