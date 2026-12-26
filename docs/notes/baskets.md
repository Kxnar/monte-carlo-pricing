# One ratio for Asian options and baskets

[SPLIT_ESTIMATOR.md](../SPLIT_ESTIMATOR.md) treats an Asian put. Nothing in it needs the prices to come from one asset. This note restates the argument for any weighted average of jointly lognormal prices, finds the two numbers that decide the gains, and treats the case the Asian option never meets: a price that falls when the average rises. I had read SPLIT_ESTIMATOR.md and `scaling.py` before writing it, so it is not an independent check of them.

## 1. The setting

Let `Y` be normal with means `μ_i` and covariance `C`, let `w_i > 0` with `Σ w_i = 1`, and

$$A=\sum_i w_ie^{Y_i},\qquad \log G=\sum_i w_iY_i,\qquad V=\sum_i w_i(Y_i-\log G)^2 .$$

`G` is the weighted geometric average, so `A >= G`. An Asian put (prices of one stock at `m` dates), a basket put (prices of `n` stocks at one date) and a put on the time average of a basket differ only in `μ`, `C` and `w`. Discounting is left out.

Write `L = s² = w'Cw` for the variance of `log G`, `M` for its mean, `d = (log K - M)/s`, and `b_i = (Cw)_i / s` for the covariance of `Y_i` with the standardised `log G`.

**Known part.** Weighting by `e^{Y_i}` divided by its mean `F_i = e^{μ_i + C_ii/2}` shifts the mean of `log G` by `s b_i`. Hence `E[(K-A) 1{G<K}] = K Φ(d) - Σ w_i F_i Φ(d - b_i)`.

**The direction that moves G.** Put `x = (log G - M)/s`. Then `Y = α + b x`, where `α` is normal with covariance `C - bb'` and independent of `x`. The average of the loadings is fixed, `Σ w_i b_i = s > 0`, but a single `b_i` can be negative.

## 2. Leading order

`A = G(1 + V/2 + ...)`. Let `v = E[V]`, `R = s/v`, and let `f = φ(d)/(sK)` be the density of `G` at the strike. In a small neighbourhood of `G = K` the band between `G` and `A` has height `D = KV/2`.

- **Put.** `(K-G)^+` is close to `Ks (d-x)^+`. Its variance is `K² s² c₀` with `c₀ = Var (d-x)^+`.
- **Control.** `GV/2` is left where `G < K`, less its regression on `(K-G)^+`: variance of order `K² v²`.
- **Split.** The remainder is `D - y` at `G = K - y`, `0 < y < D`. Second moment `f E[D³]/3 = φ(d) K² E[V³] / (24 s)`.
- **Smoothed split.** Integrating over `y` leaves `f D²/2`, with variance `f² Var(D²)/4 = φ(d)² K² Var(V²) / (64 s²)`.

Dividing,

$$\text{control}\propto R^2,\qquad \text{split}=\frac{24c_0}{\varphi(d)}\,\frac{v^3}{E[V^3]}\,R^3,\qquad \text{smoothed}=\frac{64c_0}{\varphi(d)^2}\,\frac{v^4}{\mathrm{Var}(V^2)}\,R^4 .$$

For an Asian option `v` is proportional to `L`, so `R` is proportional to `1/s`, and the powers of `1/(σ²T)` are 1, 3/2 and 2. For a basket `L` and `v` are separate: at fixed `L` the gains grow with the powers 2, 3 and 4 of `1/v`.

## 3. The second number

`R` alone does not fix the gains. The shape of `V` enters through `E[V³]/v³` and `Var(V²)/v⁴`. Take `n` assets with equal weights, forwards and volatilities `σ` and one correlation `ρ`. Then every `b_i = s`, `V` is independent of `G`, and

$$L=\sigma^2T\left(\rho+\tfrac{1-\rho}n\right),\qquad v=\sigma^2T(1-\rho)\left(1-\tfrac1n\right),\qquad \frac{V}{v}\sim\frac{\chi^2_{n-1}}{n-1}.$$

Let `c² = Var(V)/v² = 2/(n-1)`. The moments of a gamma variable give, with `Φ = Φ(d)` and `p = E(d-x)^+ = dΦ + φ(d)`,

$$\frac{\text{control}}{R^2}=\frac{4c_0}{\Phi(1+c^2)-\Phi^2-p^2(1-\Phi)^2/c_0},\quad
\frac{\text{split}}{R^3}=\frac{24c_0/\varphi}{(1+c^2)(1+2c^2)},\quad
\frac{\text{smoothed}}{R^4}=\frac{64c_0/\varphi^2}{2c^2(1+c^2)(2+3c^2)} .$$

| At the money, small volatility | `c²` | control / R² | split / R³ | smoothed / R⁴ |
|---|---:|---:|---:|---:|
| 2 assets | 2 | 1.20 | 1.37 | 1.43 |
| 5 assets | 0.5 | 3.56 | 6.83 | 26.1 |
| 30 assets | 0.069 | 8.13 | 16.9 | 421 |

The formulas hold for small `s`. At a volatility of 20% the variance of the geometric put is already well below `K² s² c₀`. Its exact lognormal value, and those of `E[G; G<K]` and `E[G²; G<K]`, can be put in place of their limits; `constants` in `benchmarks/basket_report.py` does so.

So most of the spread between families is the coefficient of variation `c` of `V`. More assets make `V` nearly constant. That helps the control and the split up to a limit (`c → 0`) and the smoothed split without limit, as `1/c²`.

In general `V` is a quadratic form in normals with several eigenvalues, and a gamma variable with the same `c` is only an approximation. When the loadings differ, `V` also depends on `x`; the split and the smoothed split then see `V` at `G = K`, the control sees it on all of `G < K`. `scaling.leading_terms` treats both exactly.

## 4. The next order

Three things were dropped. The first two are relative errors of order `v` and `s` from expanding the exponentials. The third is of order `1/R`: the band has relative width `V/(2s)` in `x`, across which the density, and `V` itself when the loadings differ, change; and under the control the band replaces part of `GV/2`. A family with fixed volatility and `ρ → 1` keeps an error of order `s`, so its constants differ a little from the table. `leading_terms` keeps the exact lognormal averages over `G < K` and the squared mean of the remainder, which removes part of these errors.

## 5. Where the statement fails

- **`R` of order one.** The band is as wide as the noise of `log G`. Independent assets do this: with `ρ = 0`, `R = 1/(σ√T √n (1-1/n))`, which falls as assets are added. `predicted_gains` refuses `R < 1`.
- **`L` large at fixed `v`.** The variance of the put stops growing with `L`, and `f` keeps falling as `1/s`. The powers of `s` fall from 2, 3, 4 to 1, 1, 2.
- **Prices of different size.** If the `μ_i` differ by a fixed amount, `V` has a part `Σ w_i(μ_i - M)²` that does not shrink with the noise, so `R` stops growing. Here there is a cure. The same average is `Σ w'_i e^{Y'_i}` with `w'_i = w_i F_i / Σ w_j F_j` and `Y'_i = Y_i + log(w_i/w'_i)`. All terms now have the same forward, and `Σ w'_i Y'_i` defines another geometric average that is still below `A`. For options on baskets this choice of weights is the natural one; the textbook geometric average with weights `w_i` is not.
- **Different volatilities as `ρ → 1`.** The `Y_i` then still spread, by `(b_i - s) x`. The terms `-C_ii/2` in the means differ too. `R` then stops growing, and at a strike where these two parts nearly cancel the remainder keeps shrinking all the same.
- **Negative loadings.** Section 6. They also bound `R`: `E[V] >= w_i E[(Y_i - log G)²] > w_i L` for that price, so `R < 1/(w_i s)`.
- **A tiny weight on a volatile price.** `V` is then small although `Y_i - log G` is not, so `A = G(1 + V/2)` is a poor expansion and the constants are wrong.

## 6. A price that falls when the average rises

For fixed `α`, `h(x) = log A(x) - log K` is the logarithm of a sum of exponentials of linear functions, so it is convex. When every `b_i >= 0` it is also increasing. The band `{G < K < A}` is then one interval `(x_A, x_G)`, with `x_G = d`.

If some `b_i < 0`, `h` rises in both directions. The set `{h <= 0}` is an interval `[x₁, x₂]` or empty. It lies to the left of `x_G`, because `A >= G >= K` from there on. The remainder is therefore the integral of `(A - K) φ` over

$$(-\infty,x_1)\cup(x_2,x_G),\qquad\text{or over all of }(-\infty,x_G)\text{ if } h>0 \text{ throughout.}$$

Newton's method from `x_G` finds only `x₂`. Dropping the left piece makes the price too low by `E[(A-K)^+ 1{G<K, x<x₁}]`. This is no rounding matter: it is the event that the hedging asset alone is worth more than the strike. It vanishes exponentially as the volatilities fall, so it does not touch the powers above, but at a low strike and high volatility it is large. The empty case can also occur without a negative loading, if a loading is zero or small.

Newton's method on a convex function started where `h > 0` moves towards the zero and never passes it, from either side. If the slope changes sign first, there is no zero. A computed `x₁ >= x₂` says the same, and the two pieces then join into one.

## 7. What is known

Conditioning on the geometric average is due to Curran (1994), who treats portfolios as well as Asian options. Dingeç and Hörmann (2013) combine it with conditional Monte Carlo for basket and Asian options under Black-Scholes; that is the smoothed split. I know both papers only from their abstracts and from summaries, so I cannot say how they treat negative loadings. Five web searches (26 December 2026: basket options with geometric control and conditional Monte Carlo, order in volatility or correlation; Dingeç and Hörmann; Curran's bound with negative correlation; dispersion of log-prices and the efficiency of the control) did not turn up the powers of `R`. That is a short search, and they may well be known.

- M. Curran (1994), Valuing Asian and portfolio options by conditioning on the geometric mean price, *Management Science* 40(12), 1705-1711.
- K. D. Dingeç and W. Hörmann (2013), Control variates and conditional Monte Carlo for basket and Asian options, *Insurance: Mathematics and Economics* 52(3), 421-434.

## 8. Compared with a second derivation

The last two points of section 5 (the bound on `R` and the tiny weight) are not mine. They come from a derivation made for this project by someone who had not seen this one, on the branch `work/verify-references` (`docs/notes/one-ratio.md`). Its leading terms, powers and constants are the ones above. It differs in one definition: it divides by `E[V | G = K]` where `R` here has `E[V]`. For exchangeable assets the two are equal. Otherwise the conditional mean is the better number for the split and its smoothed form, because they see only the band at the strike.
