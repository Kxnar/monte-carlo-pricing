# Splitting an Asian put into a known part and a small remainder

The usual way to price an arithmetic Asian option by simulation is to use the geometric Asian option as a control variate. This note explains how much that can gain and where the gain ends, and derives a better use of the same information. The code is in `mcpricing/conditioning.py`. The measurements are in [`results/split-v1`](../results/split-v1/FINDINGS.md).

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

`log A(x)` is convex, so Newton's method started at `x_G` moves towards `x_A` without passing it. The interval is short and the integrand analytic, so six Gauss-Legendre nodes are enough. Every path now contributes a positive, smooth value.

Replacing a random variable by its conditional mean never raises the variance and leaves the expectation unchanged. Dingeç, Sak and Hörmann (2015) combine a control variate with conditional Monte Carlo for Asian options in this way, under Lévy, Heston and regime-switching models.

## 4. How the three gains scale

Each step improves the power of `σ²T`, not only the constant. Under GBM the leading terms can be computed without simulation. Given `log G` the log-prices are normal, so `V` is a quadratic form in normals, and its moments follow from its cumulants.

Let `f` be the density of `G` at the strike and `D = KV/2` the height of the band `A - G` there, with `V` taken given `G = K`.

- **Control.** The noise is `GV/2` on the paths that end in the money. Integrating over `log G` gives the variance that the best coefficient leaves.
- **Split.** With `G = K - y`, the remainder is `D - y` for `0 < y < D`. Its second moment is `f E[D³]/3`. Since `f` is of order `1/(σ√T)` and `D` of order `σ²T`, this is of order `(σ√T)^5`.
- **Smoothed split.** Averaging over `y` as well leaves `f D²/2` on every path, whose variance is `f² Var(D²)/4`, of order `(σ√T)^6`.

Divided into the variance of the payoff, which is of order `(σ√T)²`, these give gains of order

$$\frac1{\sigma^2T},\qquad \frac1{(\sigma^2T)^{3/2}},\qquad \frac1{(\sigma^2T)^2}.$$

`predicted_gains` computes the constants. There is nothing to fit. Here is the at-the-money case with twelve monthly fixings, one year and no interest ([`results/scaling-law-v1`](../results/scaling-law-v1/FINDINGS.md), 2^20 paths per row, jackknife standard errors):

| Volatility | Control, predicted | simulated | Split, predicted | simulated | Smoothed, predicted | simulated |
|---:|---:|---:|---:|---:|---:|---:|
| 5% | 23,160 | 23,230 (94) | 7,576,000 | 7,700,000 (400,000) | 2,109,000,000 | 2,090,000,000 (26,000,000) |
| 10% | 5,765 | 5,860 (19) | 909,800 | 870,000 (36,000) | 126,600,000 | 126,000,000 (1,300,000) |
| 20% | 1,427 | 1,469 (6.3) | 105,100 | 105,000 (3,200) | 7,312,000 | 7,430,000 (76,000) |
| 40% | 347 | 366 (1.2) | 11,280 | 10,800 (280) | 393,300 | 387,000 (4,200) |
| 60% | 149 | 161 (0.58) | 2,885 | 2,840 (47) | 67,590 | 64,800 (710) |
| 80% | 81.01 | 89.3 (0.27) | 1,057 | 1,010 (17) | 18,810 | 17,300 (220) |

![Predicted and simulated gains](../results/scaling-law-v1/law.svg)

The prediction drops terms of higher order in `σ√T`. It is off by at most 10%, at 80% volatility. The calculation also covers strikes away from the money, uneven dates, interest and dividends. On the five contracts of the workbench, at one strike each, it is within 17% of the simulated gain for the control, 7% for the split and 11% for the smoothed split.

The powers themselves need the carry `(r - q)T` to be small against `σ√T`. With a fixed carry and a falling volatility, the forward prices at the fixings differ by more than the noise does. The gap between the averages then has a part that does not shrink, and the gains grow more slowly than the powers say. `predicted_gains` includes this.

I derived these orders here. A second derivation, made without sight of the code, gave the same orders and constants. A short literature search did not turn them up, but they may well be known.

**Under Heston.** Multiply `v_0` and `θ` by `λ` and `ξ` by `√λ`. The equation for `v` is then solved by `λ` times the old variance path, so every log-return has a random part of order `√λ`, and `V` is of order `λ`. The steps above go through with `λ` in the place of `σ²T`, provided the moments of `V` they use are finite. The powers are the same. The constants are not: they now contain moments of the random total variance, and there is no closed formula for them here.

The simulations agree, but the approach can be slow. For the smoothed split in case B, the slope is between -1.97 and -2.08 over a factor of 1,024 in variance. In case C, with correlation -0.9 and a very volatile variance, the slopes reach -0.92 and -1.94 only at the smallest sizes. At its actual size the control's gain there falls with a power between -0.5 and -0.7, so it fades more slowly than the law says.

## 5. What is unbiased, and for what

- One observation is one path. Standard errors are the usual ones.
- The known part belongs to the continuous-time model. The remainder is simulated with a finite number of variance steps, so the estimator is biased by the time-stepping error of the remainder alone.
- Under GBM the paths are exact and there is no such bias.

## 6. Where it stops working

- **The split without smoothing, in small samples.** If no path lands in the band, the sample variance is zero. The error bar can be trusted only when several dozen paths are expected there. In case C at strike 120 one path in 9,500 reaches it, and a 95% interval from 256 paths holds 2% of the time. Smoothing gives every path a positive value and repairs most of this ([measurements](../results/split-v1/FINDINGS.md)).
- **Far out of the money with a very volatile variance.** The remainder is then carried by rare paths with high variance. In case C at strike 80 its kurtosis is about 2,500, and a small sample understates its own standard error.
- **Long maturities.** `V` grows with `T`, the band widens and the gain falls.
- **When a deterministic price is available.** The recursions of [REFERENCE_PRICES.md](REFERENCE_PRICES.md) overtake any simulation once a small enough error is wanted. Under GBM they win at every error level.
- **Tried and not kept.** Sampling the variance from an exponentially tilted law handles the first problem in principle. Tilting a noncentral chi-square gives another one, so the weights are exact and cheap. In case C at strike 80 it cut the variance only about 3.5 times, at the price of a pilot run.

## References

- M. Curran (1994), Valuing Asian and portfolio options by conditioning on the geometric mean price, *Management Science* 40(12).
- L. C. G. Rogers and Z. Shi (1995), The value of an Asian option, *Journal of Applied Probability* 32(4).
- K. D. Dingeç, H. Sak and W. Hörmann (2015), Variance reduction for Asian options under a general model framework, *Review of Finance* 19(2).
- A. Kemna and A. Vorst (1990), A pricing method for options based on average asset values, *Journal of Banking and Finance* 14(1).
