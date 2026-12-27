# How much can six integration points miss?

**The GBM screen caught the four largest average errors, including the
0.164 overprice.** It missed six contracts where individual paths were
inaccurate, but their average errors were small compared with sampling
noise. At nearly perfect Heston correlation, the average error reached
9.3% of a sampling standard error. A normal CDF formula was far more
accurate on the worst cases but sometimes gave a negative value for a
nonnegative remainder. The pricers keep the existing rule and now offer
a separate integration check.

## Five largest average errors

These are paired differences at 4,096 paths, ranked by absolute mean.
Prices include discounting. Positive means six nodes gave a higher price.
The last column divides the absolute mean difference by one reference
sampling standard error (SE).

| Case | Volatility | Strike | Dates | Screen | Worst path | Mean difference | In SEs |
|---|---:|---:|---:|---|---:|---:|---:|
| 34 | 0.0001 | 135.391 | 2 | Reject | 0.170 | +0.164166 | 12,881 |
| 35 | 0.0002 | 135.391 | 2 | Reject | 0.0155 | +0.013521 | 542 |
| 33 | 0.00001 | 135.391 | 2 | Reject | 0.00788 | −0.00004917 | 38.8 |
| 36 | 0.0005 | 135.391 | 2 | Reject | 0.0000347 | −0.00002220 | 0.367 |
| 62 | 2 | 25 | 252 | Allow | 0.0256 | +0.00002090 | 0.0000314 |

All five have spot 100 and eight years to maturity. The first four have
5% carry and the last has zero carry. In case 34 the error was already
0.16433 at 256 paths and 0.16429 at 1,024. More paths narrowed the sampling
interval around the wrong price. Case 33 used a different branch. Above
38 standard deviations the kernel used the sampled payoff instead of
integrating. This adds noise even when the fallback is unbiased.
The ratios use the variance of the integrated reference, which can be
much smaller than the fallback variance.

## What the screen missed

The [plan](PLAN.md) flags an absolute path error above 0.000001 or an
absolute mean error above both 0.0000000001 and 1% of sampling SE at
256, 1,024 or 4,096 paths. Of 70 GBM contracts, the screen rejected
37. Four were flagged (33–36) and 33 were false alarms on these draws.
Of 33 it allowed, 27 passed and six failed only the path check (50–52
and 62–64). All six had volatility 2, eight years and zero carry.
Case 62's median absolute path error was just 1.52 × 10⁻¹².
A check with the other shocks set to zero cannot see the widest paths.

The five Heston cases have no such screen. The original case C passed at
all three strikes. At strike 100 with correlation −0.99999 and +0.99999,
the worst paths missed by 0.05154 and 0.05143. The respective mean errors
were +0.00000688 and +0.00001257 (0.075 and 0.093 SEs). Both samples
contained many fallback paths.

The panel deliberately includes extreme contracts. Sample differences cannot
bound the bias or tell us how often errors occur on traded contracts. Forty reference
samples at 4,096 paths had zero measured SE, including remote tails that the direct
integrator truncates. Ratios can also be misleading when SE is tiny.
Case 54 missed by 1.57 SEs but only 2.8 × 10⁻²³ in price units.

## Checking the integral

Write log stock prices as αⱼ + βⱼx with standard normal x, and let
a and b be the arithmetic and geometric strike crossings. Completing the
square shifts each stock's normal density by βⱼ. With Φ the normal CDF,
the undiscounted conditional remainder is

$$
\frac{1}{m}\sum_j e^{\alpha_j+\beta_j^2/2}
[\Phi(b-\beta_j)-\Phi(a-\beta_j)] - K[\Phi(b)-\Phi(a)].
$$

The [reference](../../benchmarks/conditional_reference.py) regresses log
levels on their sum, solves for the arithmetic crossing at 50 decimal
digits and evaluates the formula with complementary error functions.
A second implementation projects return shocks, bisects the payoff boundary
and integrates the positive payoff directly with 16 Gauss–Legendre nodes
per panel of at most two standard deviations. It covers −12 through
12 plus the largest β, stopping at the geometric boundary. It shares
neither the projection code nor the root solver with the formula.

We used direct integration on all 307,200 paths and checked the first 16
and each method's worst path at each prefix against the high-precision
formula. The largest difference in 1,376 distinct checks was 5.46 × 10⁻¹².
The study measures the NumPy kernel before screening. It does not validate
every native optimization, any Greek or the model's discretisation.

## Why keep six nodes?

The [float64 CDF](../../mcpricing/conditional_cdf.py) passed every price
tolerance. Its largest absolute path error was 1.25 × 10⁻¹¹ and its largest
absolute mean error at 4,096 paths was 1.01 × 10⁻¹³. But on narrow bands
nearly equal cash and stock terms subtract away the significant digits.
It gave 4,517 negative remainders, failing the prespecified nonnegativity
test. The smallest was −5.55 × 10⁻¹⁵. Six nodes also gave 135 negatives,
as low as −1.65 × 10⁻²². Neither method clips them.

| Scalar evaluations across the panel | Six nodes | CDF |
|---|---:|---:|
| Exponentials in boundary search | 36,027,724 | 97,357,324 |
| Exponentials after search | 76,128,827 | 24,297,472 |
| Complementary error functions | 0 | 49,209,344 |

After the search the CDF method used fewer calls in total. The functions
have different costs. The six-node count includes the payoff fallback on
154,757 paths. The CDF check solves the boundary even on remote tails.

## Published results

All 15,360 held-out prices from the three [v2 splits](../contract-grid-v2/FINDINGS.md)
reproduced exactly on their original seeds. Substituting the CDF on the
same draws changed 11,785 prices in the last digits. The largest change
was 8.80 × 10⁻¹¹ on G12, Sobol split, trial 33. Its RMSE increased from
0.003587150678 to 0.003587150682, the largest change across 240 comparisons.
All RMSEs agreed to six significant figures. No pass decision changed.
N01, N09 and N10 still missed. This checks the frozen budgets, without
refitting controls or repeating pilot selection.

The [18 smoothed variance gains](scaling.csv) reproduced at published
precision using the original groups of paths. Replacing six nodes with the
CDF changed the gain by at most 3.10 × 10⁻¹¹ in relative terms (Heston C,
scale 1, from 11,434,032.97920 to 11,434,032.97956). The [existing change
in the theoretical predictions](../scaling-law-v1/FINDINGS.md#black-scholes)
is separate. The Heston bias diagnostic reproduced 0.000759 and the
coverage check reproduced 1,544 and 1,875 hits out of 2,048. We did not
repeat every earlier study or change any archived record.

## How to check a price

```python
from mcpricing.gbm import AsianPut, GBM
from mcpricing.prepared import prepare

put = AsianPut(100., (.5, 1.), 1.)
price = prepare(GBM(), put, "split", diagnostics=True)
estimate = price(4096, seed=42)
print(estimate.price, estimate.standard_error, estimate.numerical_error)
```

The default prepared call still returns a float. The three prepared splits,
`price_heston_asian` with smoothing, `price_asian_smooth_rqmc`,
`price_with_greeks` and `price_to_error` accept `diagnostics=True`.
The command line equivalent is `mcpricing asian --diagnostics`.
The last two functions report the price sampling error in `standard_errors[0]`.
Unchecked estimate objects and deterministic recursions return `numerical_error=None`.

The diagnostic averages **absolute** path differences so that opposite errors
cannot cancel. On case 62 it estimated 0.00004768 against a reference mean
absolute error of 0.00004768. It includes discounting and any importance weights. It costs
a second integration on each evaluation path. It can overstate the change
in the average and miss errors shared by both methods. It excludes the
known part, time stepping, Greeks and paths the sample missed. The sampling
interval still measures only variation across independent paths or scrambled
set means. The GBM screen still rejects wide central bands.

## Reproduce

From a checkout with the reference extra installed, use a fresh output folder.
The study used Python 3.13.13, NumPy 2.5.5 and mpmath 1.4.1 with gmpy2 2.3.2.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/numerical_error.py local-results/integration --save-paths
python benchmarks/integration_replay.py local-results/integration
python benchmarks/integration_replay.py local-results/integration --scaling
python benchmarks/heston_diagnostics.py
python benchmarks/split_study.py table --output results/scaling-law-v1
```

[Panel](panel.csv) rows follow the [plan](PLAN.md) in draw order.
`mean` is method minus reference, `mae` is mean absolute error and
`worst` is maximum absolute error at zero-based `index`. The two ratios
divide absolute errors by the reference sampling SE. Blank ratios mean zero
estimated variance. `flag` applies to that prefix. Evaluation counts cover
the full block only. `checks` and `discrepancy` give the number of distinct
high-precision checks and largest absolute disagreement for the whole case.
The optional path files hold the discounted remainders for all three methods.
In the [replay](replay.csv), `trial` is the zero-based holdout with the
largest absolute change and `change` is CDF RMSE minus archived RMSE.
