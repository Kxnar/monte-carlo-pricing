# How the reference prices are computed

An estimator's error can only be measured against a value more accurate than the estimator. Good variance reduction makes that awkward. In `results/workbench-final-v3`, the 24 pooled control-variate runs for the monthly at-the-money case have a standard error of 0.00015, and the simulated reference they are compared with has 0.00011, so no smaller error could be seen. This note derives the deterministic prices used instead. None of them has sampling error.

| Module | Price | Model |
|---|---|---|
| `mcpricing/convolution.py` | arithmetic Asian put, with delta, gamma and vega | GBM |
| `mcpricing/heston.py` | European and geometric Asian puts, with delta | Heston |
| `mcpricing/heston_asian_reference.py` | arithmetic Asian put, with delta and gamma | Heston |

Throughout, the fixings are `t_1 < ... < t_m = T`, `X_k` is the log-return over the k-th interval, `Δ_k` its length, and `A` the arithmetic average of the stock at the fixings.

## 1. The average is a chain of one-dimensional problems

The sum of the fixings nests:

$$\frac{mA}{S_0}=e^{X_1}\bigl(1+e^{X_2}(1+\cdots(1+e^{X_m}))\bigr).$$

Set `L_m = X_m` and `L_k = X_k + log(1 + exp(L_{k+1}))`. Then `A = S_0 exp(L_1) / m`. Each step adds one independent return to a function of one variable, so a price that looks m-dimensional needs only m one-dimensional integrals. This is the recursion of Carverhill and Clewlow (1990).

Under GBM, `X_k` is normal with mean `(r - q - σ²/2) Δ_k` and variance `σ² Δ_k`. Writing `φ_k` for its density, the density of `L_k` is

$$f_k(x)=\int \varphi_k\bigl(x-\log(1+e^u)\bigr)f_{k+1}(u)\,du .$$

**The kink.** Applying the payoff to `f_1` would put the corner of `(K - A)^+` on the grid, and accuracy would drop to second order in the step. Conditioning on `L_2 = u` avoids it. Given `u`, `A = S_0(1+e^u)/m · e^{X_1}` is lognormal, and the expected payoff is a Black formula, which is smooth in `u`. One smooth integral over `f_2` remains.

**Why the trapezoidal rule is enough.** For a function analytic in a strip and decaying at both ends, the trapezoidal rule on the whole line has an error that falls exponentially in 1/step. Every integrand here is a normal density times a smooth function. The strip ends at the branch points `±iπ` of `log(1 + e^u)`, so the step is kept below 1/3 as well as below a third of the smallest standard deviation. For the monthly at-the-money case the price is within 4e-13 of its converged value with 77 grid points and within 1e-14 with 92.

**Where to cut the line.** `L_k` is a log-sum-exp of a Gaussian vector. Its gradient with respect to the underlying independent normals is a weighted average of the partial-sum coefficients, so its norm is at most the standard deviation `s` of the longest partial sum. Gaussian concentration then gives `P(|L_k - E L_k| > w s) <= 2 exp(-w²/2)`, and Jensen's inequality brackets the mean:

$$\log n+\text{average of the partial-sum means}\;\le\;\mathbb E L_k\;\le\;\log\mathbb E e^{L_k}.$$

At `w = 9` the bound is below 1e-17 per step, and the bounds of the steps add up.

**Greeks.** Delta and gamma act only on the Black formula, through its spot. Vega has two parts. The Black formula contributes its own vega. The densities also depend on `σ`: with `z` the standardised return,

$$\partial_\sigma\varphi_k=\varphi_k\left(\frac{z^2-1}{\sigma}-z\sqrt{\Delta_k}\right),$$

and `g_k = ∂f_k/∂σ` follows the same recursion as `f_k` with this extra term.

**Checks.** Prices agree with Černý and Kyriakou (2011) to the 1e-7 they quote, with Black-Scholes at one fixing, with a different conditioning order at two fixings, and with the saved QuantLib simulations.

This also settles a practical point. For one Asian option under GBM, this calculation takes about 20 ms at twelve fixings and beats every simulation in the repository. Simulation earns its place when the model or the payoff no longer reduces to one dimension.

## 2. Heston: the geometric average

With `x = log S`, Heston's variance `v` is affine, so

$$\mathbb E\left[e^{a(x_T-x_t)+bv_T}\mid v_t\right]=e^{A(\tau)+D(\tau)v_t},\qquad D'=\tfrac12\xi^2D^2-\beta D+\tfrac12(a^2-a),\quad D(0)=b,$$

with `β = κ - ρξa` and `A' = (r - q)a + κθD`. With `d = sqrt(β² - ξ²(a² - a))` and `c = β - ξ²b - d`, the solution is

$$R(\tau)=1+\frac c2\,\frac{1-e^{-d\tau}}d,\qquad D(\tau)=\frac1{\xi^2}\left(\beta-d-\frac{c\,e^{-d\tau}}{R(\tau)}\right),\qquad\int_0^\tau D=\frac{(\beta-d)\tau-2\log R(\tau)}{\xi^2}.$$

Written this way nothing divides by `d` except in `(1 - e^{-dτ})/d`, which tends to `τ`. The usual form divides by zero when the two roots of the quadratic coincide.

The log of the geometric average is `Σ x(t_k) / m`. Working back from the last fixing, the return on interval k carries weight `(m - k + 1)/m`, and the end value of `D` on one interval is the start value `b` on the one before. The transform is exact for any fixing dates (Kim and Wee, 2014).

**The logarithm.** Heston formulas are known for jumping to the wrong branch of the complex logarithm, which gives plausible but wrong prices. The correct value is the one continuous in `τ`. If `|c|τ <= 1`, then `R` stays within 1/2 of one, because `|1 - e^{-w}| <= |w|` when `Re w >= 0`. If `g = c/(c + 2d)` lies in the unit disc, write `R = (1 - g e^{-dτ})/(1 - g)`. Both factors stay in the right half-plane, so the difference of their principal logarithms is continuous. If neither holds the interval is halved. The exponent, not only its exponential, is tested against direct integration of the equations.

**From transform to price.** `E[(K - G)^+] = K - E[min(G, K)]`, and Lewis's contour gives

$$\mathbb E[\min(G,K)]=\frac{\sqrt{S_0K}}{\pi}\int_0^\infty\operatorname{Re}\frac{e^{-iuk}\,\phi(u-\tfrac i2)}{u^2+\tfrac14}\,du,\qquad k=\log\frac K{S_0}.$$

The integrand decays like `exp(-cu)` with `c` proportional to the variance, which can take thousands of points. Substituting `u = sinh(t)/2` makes the decay double exponential. The poles at `±i/2` move to `t = ±iπ/2`, so the integrand is still analytic in a strip around the real axis and the trapezoidal rule still converges exponentially: halving the step about squares the error. The step is halved until the price moves by less than 1e-9 of the spot. For cases A to C at the money that takes 74 to 153 points, and at strike 60 up to 2,313. Boyarchenko and Levendorskiĭ (2019) study this substitution, for the Heston model among others.

**Checks.** European prices agree with QuantLib to 1e-9 in the tests. For the geometric Asian, QuantLib's engine stops its integral at 100 by default. In a case with little mean reversion and high volatility of variance (Andersen's case I, twelve fixings) that is worth 0.016 on a price of 3.50. With the limit at 400 the two agree to 1e-5.

## 3. Heston: the arithmetic average

The nesting in section 1 still holds, but the returns are linked through the variance. The recursion therefore carries `v`, the variance at the start of the interval. With `F_k(z; v) = E[exp(z L_k) | v]`,

$$F_k(z;v)=\int\psi_k(z;v,w)\,H_{k+1}(z;w)\,dw,\qquad H_{k+1}(z;w)=\int e^{z\log(1+e^u)}f_{k+1}(u;w)\,du,$$

where `ψ_k(z; v, w) dw = E[exp(zX_k); v_{t_k} ∈ dw | v]` is the transform of one return restricted to where the variance ends.

**The restricted transform.** Given the variance path, the return is normal, with `I` the integrated variance:

$$X=(r-q)\tau+\frac\rho\xi(w-v-\kappa\theta\tau)+\left(\frac{\rho\kappa}\xi-\frac12\right)I+\sqrt{(1-\rho^2)I}\,Z .$$

Averaging over `Z` leaves `exp(-cI)`, with `-c = z(ρκ/ξ - 1/2) + z²(1 - ρ²)/2`. Now change the mean-reversion speed from `κ` to `γ`, keeping `κθ` fixed. Girsanov's theorem gives

$$\frac{d\mathbb P_\kappa}{d\mathbb P_\gamma}=\exp\left(\frac{\gamma-\kappa}{\xi^2}(w-v-\kappa\theta\tau)+\frac{\gamma^2-\kappa^2}{2\xi^2}I\right).$$

Choosing `γ² = κ² + 2ξ²c` cancels `I` exactly. This `γ` equals the `d` of section 2. What remains is the square-root process's transition density with speed `γ`, a noncentral chi-square density containing the Bessel function `I_ν`, `ν = 2κθ/ξ² - 1`. The formula continues to complex `γ` with positive real part. This is the argument Broadie and Kaya (2006) use for exact simulation.

**The variance integral.** Near zero the density behaves like `w^ν`, which is unbounded when `2κθ < ξ²`. In `y = sqrt(w)` the factor is `y^(2ν+1)` times a smooth function, so Gauss-Jacobi nodes with that weight handle it without loss.

**The cut-off in frequency.** Densities are recovered from their transforms on a finite range of frequencies. When the variance can sit near zero the return has a sharp peak, its transform decays slowly, and cutting it off abruptly makes the density ring. The first version did this: in case C the price moved by 0.014 when the cut-off went from 1,000 to 4,000. The ringing is harmless in itself, because the density is only ever integrated against the smooth function `exp(z log(1 + e^u))`. The damage comes from cutting the ripples again at the ends of the grid. Fading the transform out smoothly between half the cut-off and the cut-off removes them. Case C then changes by less than 1e-6 between cut-offs of 400 and 800, and case A has ten stable digits at 200.

**Accuracy.** Each setting is refined on its own and the largest change is reported in `results/heston-reference-v1`, next to an independent simulation of the same price. The mass and the forward are known exactly, so the code compares them with what the recursion gives and refuses an answer when either is off by more than 1e-7.

**Greeks.** The spot enters the last Fourier integral only as `S_0^z`, so each derivative in `log S_0` is a further factor `z`. Delta and gamma cost nothing extra and have no step size.

**Where it needs help.** The default settings suit maturities of about a year. Case C is off by 1e-6 in price and 2e-5 in vega with them, and ten years are refused until `half_range` is raised. With a strongly positive correlation and a volatile variance the default range of the variance is too short, because the stock-weighted measure reverts at the slower speed `κ - ρξ`. The code then refuses as well, and a larger `variance_max` is needed. Daily fixings are refused.

## References

- A. Carverhill and L. Clewlow (1990), Flexible convolution, *Risk* 3(4).
- A. Černý and I. Kyriakou (2011), [An improved convolution algorithm for discretely sampled Asian options](https://openaccess.city.ac.uk/id/eprint/12180/), *Quantitative Finance* 11(3).
- B. Kim and I.-S. Wee (2014), Pricing of geometric Asian options under Heston's stochastic volatility model, *Quantitative Finance* 14(10).
- M. Broadie and Ö. Kaya (2006), Exact simulation of stochastic volatility and other affine jump diffusion processes, *Operations Research* 54(2).
- S. Boyarchenko and S. Levendorskiĭ (2019), [SINH-acceleration: efficient evaluation of probability distributions, option pricing, and Monte-Carlo simulations](https://arxiv.org/abs/1808.05295), *International Journal of Theoretical and Applied Finance* 22(3).
- A. Lewis (2001), A simple option formula for general jump-diffusion and other exponential Lévy processes.
- L. Andersen (2008), Simple and efficient simulation of the Heston stochastic volatility model, *Journal of Computational Finance* 11(3).
