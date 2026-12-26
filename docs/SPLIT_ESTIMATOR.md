# Splitting an Asian put into a known part and a small remainder

The usual way to price an arithmetic Asian option by simulation is to use the geometric Asian option as a control variate. This note explains how much that can gain and where the gain ends, and derives a better use of the same information. The code is in `mcpricing/conditioning.py`, `scaling.py` (section 4) and `split_greeks.py` (section 5). The measurements are in [`results/split-v1`](../results/split-v1/FINDINGS.md).

Notation: `A` and `G` are the arithmetic and geometric averages of the stock at the fixings `t_1 < ... < t_m = T`, and `K` is the strike. Discounting is left out of the formulas.

## 1. What the geometric control leaves behind

Let `V` be the variance of the `m` log-prices of one path around their own mean. Expanding the exponential around that mean gives

$$A = G\left(1+\tfrac12V+\cdots\right).$$

Where both puts pay, they differ by about `GV/2`. The log-prices move by an amount of order `σ√T`, so `V` is of order `σ²T`, and so is the noise left by the control. The noise of the payoff itself is of order `σ√T`. The variance reduction is therefore of order `1/(σ²T)`: it falls as volatility and maturity rise. A ratio measured in one mild case says little about another.

## 2. The split

By the inequality of the means, `A >= G`. If `G >= K` the put pays nothing. Hence, on every path,

$$(K-A)^+=\underbrace{(K-A)\,1_{G<K}}_{\text{mean known exactly}}+\underbrace{(A-K)^+\,1_{G<K}}_{\text{remainder}} .$$

The remainder is nonzero only when `G < K < A`. That band has width of order `σ²T` while `log G` spreads over `σ√T`, so few paths fall in it. Nothing is fitted: the first term enters with coefficient one, and no pilot run is needed. Its mean is also a lower bound on the price.

This is Curran's (1994) conditioning argument. The lower bound is the one of Rogers and Shi (1995).

**Known part under GBM.** `log G` is normal. Weighting by `S_j` shifts its mean by `Cov(log S_j, log G)`, so each `E[S_j; G < K]` is a normal probability.

**Known part under Heston.** Write `Y = log(G/S_0)` and `k = log(K/S_0)`. For `c > 0`,

$$\frac1{2\pi i}\int_{c-i\infty}^{c+i\infty}\frac{e^{z(Y-k)}}z\,dz=1_{Y>k},$$

and for `c < 0` the same integral is `-1{Y < k}`. Multiplying by `K - A` and taking expectations leaves two transforms, `E[e^{zY}]` and `E[S_j e^{zY}]`. Both are exponentials of weighted sums of log-returns, so the backward recursion of `heston.py` gives them. The factor `S_j` adds one to the weight of every return up to fixing `j`. The integral is computed after the substitution `u = sinh(t)/2`, as in section 2 of [REFERENCE_PRICES.md](REFERENCE_PRICES.md).

These transforms need moments slightly outside the range that always exists. The Riccati equation then blows up in finite time. The time of the blow-up is known in closed form, and the code refuses parameters that reach it.

## 3. Smoothing the remainder

Only a few paths in a thousand reach the band, so the remainder has few contributions and a high kurtosis. It can be integrated along one direction.

Under Heston, the log-returns are independent normals once the variance path is known. Under GBM they are normal from the start. Let `w_i = (m-i+1)/m` be the weight of return `i` in `log G`, `s_i` its conditional standard deviation, and `s² = Σ w_i² s_i²`. Split the vector of standard normals into a multiple `x` of the unit vector `u_i = w_i s_i / s` and the part orthogonal to it. Then

$$\log S_j=\alpha_j+\beta_jx,\qquad \log G=M+sx,\qquad \beta_j=\sum_{i\le j}s_iu_i\ge0,$$

with `x` standard normal and independent of the `α_j`. For fixed `α`, `A` increases with `x`. It reaches `K` at some `x_A`, and `G` does at `x_G = (log K - M)/s >= x_A`. The conditional mean of the remainder is

$$\int_{x_A}^{x_G}(A(x)-K)\,\varphi(x)\,dx .$$

`log A(x)` is convex, so Newton's method started at `x_G` moves towards `x_A` without passing it. Six Gauss-Legendre nodes worked well on the main grid. When correlation approaches ±1 the normal density can become too narrow for six nodes (section 7).

Replacing a random variable by its conditional mean never raises the variance and leaves the expectation unchanged. Dingeç, Sak and Hörmann (2015) combine a control variate with conditional Monte Carlo for Asian options in this way, under Lévy, Heston and regime-switching models.

## 4. How the three gains scale

Let `L` be the variance of `log G` and `D = KV/2` the height of the band `A - G` at `G = K`. Let `f` be the density of `G` at the strike.

- **Plain simulation.** The variance of the payoff is of order `L`.
- **Control.** The noise is `GV/2` on the paths that end in the money. Integrating over `log G` gives the variance that the best coefficient leaves, of order `E[V]²`.
- **Split.** With `G = K - y`, the remainder is `D - y` for `0 < y < D`. Its second moment is `f E[D³]/3`. Since `f` is of order `1/√L`, this is of order `E[V]³/√L`.
- **Smoothed split.** Averaging over `y` as well leaves `f D²/2` on every path, whose variance is `f² Var(D²)/4`, of order `E[V]⁴/L`.

So the three gains are of order

$$R^2,\qquad R^3,\qquad R^4\qquad\text{with}\qquad R=\frac{\sqrt{\operatorname{Var}(\log G)}}{\mathbb E[V]} .$$

`R` compares the noise that both averages share with the gap between them. The argument uses only that `A` is a weighted average of lognormals and `G` the matching geometric average, so it holds for baskets too. For an Asian option in the small-noise limit below, both `L` and `E[V]` are of order `σ²T`. The gains are then of order

$$\frac1{\sigma^2T},\qquad \frac1{(\sigma^2T)^{3/2}},\qquad \frac1{(\sigma^2T)^2}.$$

**What it needs.** Let `h = σ√T` decrease to zero with the relative fixing dates fixed and at least two distinct positive dates. Assume `log(K/S)/h` and `(r − q)T/h` converge to finite values. Then the strike stays within a bounded number of standard deviations of the mean of `log G`. With fixed nonzero log moneyness the density at the strike can instead become exponentially small. With a single fixing the arithmetic and geometric averages coincide.

Three other cases can break the scaling law.

- The forward prices at the fixings (or of the assets) differ by more than the noise does. The gap then has a part that does not shrink with the noise. This happens with a fixed carry `(r - q)T` and a falling volatility.
- `L` grows without bound. The variance of a put cannot exceed `K²/4`, so the gains then grow more slowly than the powers of `R`.
- An asset in a basket moves against the basket. `A` is then not increasing in the direction of `log G`, and the band can have two pieces.

**Finite-volatility predictions.** `mcpricing/scaling.py` expands the gap between the two averages but retains the volatility dependence of the drift, geometric payoff, strike density and conditional moments. There is nothing to fit. Given `log G` the log-prices are normal, so `V` is a quadratic form in normals, and its moments follow from its cumulants. Under GBM no simulation is needed. Here is the at-the-money case with twelve monthly fixings, one year and no interest ([`results/scaling-law-v1`](../results/scaling-law-v1/FINDINGS.md), 2^20 paths per row, jackknife standard errors):

| Volatility | Control, predicted | simulated | Split, predicted | simulated | Smoothed, predicted | simulated |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 23,160 | 23,230 (94) | 7,576,000 | 7,700,000 (400,000) | 2,109,000,000 | 2,090,000,000 (26,000,000) |
| 10% | 5,765 | 5,860 (19) | 909,800 | 870,000 (36,000) | 126,600,000 | 126,000,000 (1,300,000) |
| 20% | 1,427 | 1,469 (6.3) | 105,100 | 105,000 (3,200) | 7,312,000 | 7,430,000 (76,000) |
| 40% | 347 | 366 (1.2) | 11,280 | 10,800 (280) | 393,300 | 387,000 (4,200) |
| 60% | 149 | 161 (0.58) | 2,885 | 2,840 (47) | 67,590 | 64,800 (710) |
| 80% | 81.01 | 89.3 (0.27) | 1,057 | 1,010 (17) | 18,810 | 17,300 (220) |

![Predicted and simulated gains](../results/scaling-law-v1/law.svg)

Across these 18 comparisons the largest absolute relative difference from simulation is 9.26%, at 80% volatility. Simply using the limiting coefficients gives a different result. For this schedule they are approximately 58.1123, 985.999 and 13,735.64 multiplying `h⁻²`, `h⁻³` and `h⁻⁴`. At 80% volatility the latter two overstate the observed gains by 91% and 94%. The calculation also covers strikes away from the money, uneven dates, interest and dividends. On the five contracts of the workbench, at one strike each, it is within 17% of the simulated gain for the control, 7% for the split and 11% for the smoothed split.

An independent small-noise calculation recovered the same powers and limiting coefficients for the monthly Black-Scholes grid.

**Under Heston.** Given the path of the variance, the log-returns are independent normals. The averages above can therefore be computed for each variance path and then averaged over paths. This needs a simulation of the variance, but not of any price, and again nothing is fitted. At the money ([`results/gain-predictions-v1`](../results/gain-predictions-v1/FINDINGS.md), predicted / simulated):

| Heston case | Control | Split | Smoothed split |
|---|---:|---:|---:|
| A, mild | 766 / 804 | 92,400 / 94,900 | 4,080,000 / 4,330,000 |
| B, equity-like | 421 / 459 | 99,600 / 104,000 | 4,840,000 / 4,820,000 |
| C, hard | 240 / 263 | 164,000 / 171,000 | 10,500,000 / 11,800,000 |
| D, ten years | 41 / 53 | 704 / 959 | 4,130 / 5,710 |

It is a leading term for small variance, and over ten years it is off by up to a factor of 1.7.

For the small-noise argument under Heston, multiply `v_0` and `θ` by `λ` and `ξ` by `√λ`. The equation for `v` is then solved by `λ` times the old variance path, so `L` and `V` are of order `λ`, with strike and carry scaled as above using `√λ`. The same powers require a nondegenerate conditional return direction and enough integrability to take the limit inside the variance-path average. In particular the conditional density at the strike and its square multiply moments of the band height. Positive moments of the spread alone do not establish this. The Heston results below are numerical evidence for these families. The approach can be slow. For the smoothed split in case B, the slope is between -1.97 and -2.08 over a factor of 1,024 in variance. In case C, with correlation -0.9 and a very volatile variance, the slopes reach -0.92 and -1.94 only at the smallest sizes. At its actual size the control's gain there falls with a power between -0.5 and -0.7, so it fades more slowly than the law says.

## 5. Delta, gamma and vega

**Why the control is much weaker here.** The derivative of the payoff in the spot is `-A/S_0` where `A < K` and zero elsewhere, so it jumps at the strike. The control has the same jump, but where `G` crosses `K`. On the paths with `G < K < A` the two disagree by the whole height of the jump, and no coefficient can mend that. The noise left in delta is therefore about

$$\frac{K^2}{S_0^2}\,P(G<K<A)\approx\frac{K^2}{S_0^2}\,\frac{fK\,\mathbb E[V]}2,$$

which is of order `1/R`, while the noise of the plain delta is of order one. The gain is of order `R` instead of `R²`. Gamma needs a likelihood-ratio weight, which multiplies both variances by the same order, so its gain is also `R`. For vega the jump has the height by which `log G` itself moves. That is near zero at the money, where the gain is larger, and not elsewhere.

**Differentiating the remainder.** The remainder jumps from `A - K` to zero where `G` crosses `K`, so it cannot be differentiated path by path either. Its smoothed form can. Write it as an integral over `y = log(G/K)`. For a path with log-prices `l_j` relative to the strike, regression on `log G` gives the path that has `log G = y`:

$$K\int_{-\infty}^0\left(A(y)-1\right)^+f(y)\,dy,\qquad A(y)=\frac1m\sum_je^{\,l_j-B_j(\log G-y)},\qquad B_j=\frac{\operatorname{Cov}(l_j,\log G)}{\operatorname{Var}(\log G)},$$

with `f` the normal density of `log G` (relative to `K`), mean `M` and variance `s²`. Now the upper edge `y = 0` does not move with any parameter, and the lower one is where `A = 1`, so it adds nothing to a first derivative.

With `u = log S_0`, each `l_j` and `log G` move by one. At fixed `y` the log-prices then move by `c_j = 1 - B_j`, and `log f` by `x/s` with `x = (y - M)/s`. Writing `S_j(y)` for the terms of the average,

$$\frac{\partial}{\partial u}:\quad\int_{y_A}^0\Big[\tfrac1m\sum_jc_jS_j+(A-1)\frac xs\Big]f\,dy .$$

The second derivative has the integrand `mean(c_j² S_j) + 2 (x/s) mean(c_j S_j) + (A-1)(x²-1)/s²` and one term from the lower edge, `mean(c_j S_j)² f / mean(B_j S_j)` at `y_A`. Delta is the first derivative divided by `S_0`, and gamma is the second minus the first, divided by `S_0²`.

Vega is taken with respect to a relative change of all volatilities. Under Heston this multiplies the path of the variance by a constant, for every set of random numbers, so its derivative is exact for the simulated scheme too. The known part is differentiated in closed form under GBM and under the integral sign under Heston, except for vega, which there uses differences of the integral.

**Orders.** The smoothed remainder is `f D²/2`. A derivative in `u` divides its size by at most `s = √L`. The plain estimators of delta and gamma grow in the same way, so the gains stay of order `R⁴`. Multiplying the unsmoothed remainder by the likelihood-ratio weight of a shift of the first return is unbiased as well. It keeps the order `R³` with a worse constant.

**Measured.** Straight lines through the gains of the variance families have slope 0.87 to 1.28 in `R` for the control's delta and gamma, 2.8 to 3.4 for the split and 3.8 to 4.6 for the smoothed split. For Heston case B at the money the control gains a factor of 42 for delta and the smoothed split 859,000 ([all gains and checks](../results/split-greeks-v1/FINDINGS.md)).

## 6. What is unbiased, and for what

- One observation is one path. The sample standard deviation divided by the square root of the path count estimates sampling error only. It cannot detect time-stepping bias.
- The known part belongs to the continuous-time model. The remainder is simulated with a finite number of variance steps, so the estimator is biased by the time-stepping error of the remainder alone.
- With the geometric control and a fixed pilot slope β the Heston bias is the arithmetic put bias minus β times the geometric put bias. The cancellation can be poor, as the [C-100 check](../results/frontier-v1/FINDINGS.md) shows.
- Under GBM the paths are exact and there is no such bias.

## 7. Where it stops working

- **The split without smoothing, in small samples.** If no path lands in the band, the sample variance is zero. The error bar can be trusted only when several dozen paths are expected there. In case C at strike 120 one path in 9,500 reaches it, and a 95% interval from 256 paths holds 2% of the time. Smoothing improves coverage in these tests ([measurements](../results/split-v1/FINDINGS.md)).
- **Far out of the money with a very volatile variance.** The remainder is then carried by rare paths with high variance. In case C at strike 80 its kurtosis is about 2,500, and a small sample understates its own standard error.
- **Correlation close to ±1.** The last integral uses six Gauss-Legendre nodes. As `|ρ|` approaches one the normal density becomes narrow compared with the interval, and six nodes miss its peak. At `ρ = -0.999` this does not matter, at `-0.9999` it costs 3% of gamma in a two-date test ([check](../results/verify-greeks-v1/FINDINGS.md)).
- **Long maturities.** `V` grows with `T`, the band widens and the gain falls.
- **When a deterministic price is available.** The [recursions](REFERENCE_PRICES.md) reached a price RMSE of 0.00001 on all six [timed contracts](../results/frontier-v1/FINDINGS.md). Which method was fastest depended on the contract and target.
- **Tried and not kept.** Sampling the variance from an exponentially tilted law handles the first problem in principle. Tilting a noncentral chi-square gives another one, so the weights are exact and cheap. In case C at strike 80 it cut the variance only about 3.5 times, at the price of a pilot run.

## References

- M. Curran (1994), Valuing Asian and portfolio options by conditioning on the geometric mean price, *Management Science* 40(12).
- L. C. G. Rogers and Z. Shi (1995), The value of an Asian option, *Journal of Applied Probability* 32(4).
- K. D. Dingeç, H. Sak and W. Hörmann (2015), Variance reduction for Asian options under a general model framework, *Review of Finance* 19(2).
- A. Kemna and A. Vorst (1990), A pricing method for options based on average asset values, *Journal of Banking and Finance* 14(1).
