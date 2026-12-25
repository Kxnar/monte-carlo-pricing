"""Discretely monitored down-and-out European put under GBM: reference and Greek estimators.

Under risk-neutral geometric Brownian motion, X_t = log S_t evolves across
monitoring dates 0 = t_0 < t_1 < ... < t_m = T with independent Gaussian
increments X_{t_i} - X_{t_{i-1}} ~ N(mu_i, s_i^2), where
mu_i = (r - q - sigma^2 / 2) dt_i and s_i = sigma sqrt(dt_i).

The contract pays

    Y = exp(-r T) (K - S_T)^+ prod_{i=1}^m 1_{S_{t_i} > B},    0 < B < min(S_0, K).

1. Deterministic reference (barrier_put_reference)
--------------------------------------------------
Write b = log B and p_j(x) for the sub-probability density of X_{t_j} on the
survival event {X_{t_1} > b, ..., X_{t_j} > b}, supported on (b, inf):

    p_1(x) = phi((x - log S_0 - mu_1) / s_1) / s_1,                    x > b,
    p_j(y) = integral_b^inf phi((y - x - mu_j) / s_j) / s_j p_{j-1}(x) dx.

The final interval [t_{m-1}, t_m] is integrated in closed form: conditional on
X_{t_{m-1}} = x, the undiscounted terminal expectation is

    h(x) = K [Phi(z_k) - Phi(z_b)]
           - exp(x + (r - q) dt_m) [Phi(z_k - s_m) - Phi(z_b - s_m)],

with z_b = (b - x - mu_m) / s_m and z_k = (log K - x - mu_m) / s_m. Because
the survival cut places a jump at b, a global trapezoidal rule loses spectral
accuracy across the barrier; instead, we integrate on composite Gauss-Legendre
panels starting exactly at b (or at the negligible lower tail when b is far
below log S_0). On every panel the integrand is entire, so panel quadrature
converges rapidly. Greeks (delta, gamma, vega) are obtained by differentiating
under the integral.

2. Monte Carlo estimators of price, delta and vega
--------------------------------------------------
Each estimator reports per-path sample means and IID standard errors across n
independent paths (one independent observation = one simulated path or CRN
path tuple). Cost comparisons count actual wall-clock seconds as well as path
and step evaluations.

(a) Naive pathwise (estimate_naive_pathwise) — BIASED
    Differentiating (K - S_T)^+ inside the survival indicator while ignoring
    the jump of prod_i 1_{S_{t_i} > B} gives

        Delta_PW = -exp(-r T) (S_T / S_0) 1_{S_T < K} prod_i 1_{S_{t_i} > B},
        Vega_PW  = -exp(-r T) S_T (W_T - sigma T) 1_{S_T < K} prod_i 1_{S_{t_i} > B}.

    In the distributional sense, differentiating prod_i 1_{X_{t_i} > b} produces
    a sum of Dirac masses at X_{t_j} = b. By the Markov property at each date
    t_j, the exact omitted boundary terms are

        Delta - E[Delta_PW] = (1 / S_0) sum_{j=1}^m exp(-r t_j) p_j(b^+) v_j(b^+)
                            = -(B / S_0) dV/dB  > 0,
        Vega  - E[Vega_PW]  = sum_{j=1}^m exp(-r t_j) c_j(sigma) p_j(b^+) v_j(b^+),

    where v_j(b^+) is the continuation value at (t_j, S_{t_j} = B^+) (with
    v_m(b^+) = K - B) and c_j(sigma) = (log(B / S_0) - (r - q + sigma^2 / 2) t_j) / sigma
    is the deterministic value of dX_{t_j}/dsigma on {X_{t_j} = b}. Because
    Delta_PW <= 0 everywhere while the true delta near the barrier is positive,
    naive pathwise can even have the wrong sign.

(b) Central finite differences with common random numbers (estimate_central_fd) — BIASED
    For bump h > 0 on theta in {S_0, sigma},

        D_FD(h) = (Y(theta + h; Z) - Y(theta - h; Z)) / (2 h).

    Taylor expansion of the smooth expectation V(theta) gives
    Bias(h) = (1/6) V'''(theta) h^2 + O(h^4) = C_B h^2 + O(h^4).
    However, because Y jumps by O(1) when a path crosses the barrier between
    theta - h and theta + h, the indicator flip event has probability O(h), so

        Var(D_FD(h)) = E[(Y(theta + h) - Y(theta - h))^2] / (4 h^2) - O(1)
                     = C_V / h + O(1).

    Minimising MSE(h) ~ C_B^2 h^4 + C_V / (n h) yields an optimal bump
    h* ~ (C_V / (4 C_B^2 n))^{1/5} proportional to n^{-1/5}, giving an optimal
    RMSE proportional to n^{-2/5} (slower than the canonical n^{-1/2} rate) and
    a U-shaped error curve against h. Bump sizes are chosen on an independent
    pilot stream (tune_central_fd) and frozen before evaluation.

(c) Likelihood ratio / score function (estimate_likelihood_ratio) — UNBIASED
    The payoff Y(X) depends on (S_0, sigma) only through the Gaussian transition
    density f(X; S_0, sigma) = prod_{i=1}^m phi(Z_i) / s_i, whose support does
    not depend on (S_0, sigma). Because Y is bounded, differentiating under the
    integral is valid with no boundary terms:

        w_Delta = d/dS_0 log f   = Z_1 / (S_0 sigma sqrt(dt_1)),
        w_Vega  = d/dsigma log f = sum_{i=1}^m [(Z_i^2 - 1) / sigma - Z_i sqrt(dt_i)],

    and E[Y w_Delta] = Delta, E[Y w_Vega] = Vega. However, E[w_Delta^2] =
    1 / (S_0^2 sigma^2 dt_1) = O(m) as dt_1 -> 0, and Var(w_Vega) = 2 m / sigma^2 + T
    = O(m), so both delta and vega variances grow linearly with m.

(d) One-step survival / conditional sampling (estimate_one_step_survival) — UNBIASED
    Following Glasserman and Staum (2001), at each date i = 1, ..., m we condition
    on survival {X_i > b} given X_{i-1}. Let a_i = (b - X_{i-1} - mu_i) / s_i,
    one-step survival probability p_i = Phi(-a_i), and draw Z_i > a_i by inverse
    transform from independent U_i ~ Uniform(0, 1):

        Phi(-Z_i) = U_i Phi(-a_i),    X_i = X_{i-1} + mu_i + s_i Z_i.

    The weighted payoff Y_OSS = exp(-r T) W_m (K - exp(X_m))^+, with
    W_m = prod_{i=1}^m p_i, has expectation V and is continuous in (S_0, sigma)
    for fixed U (no barrier indicator jump; only a Lipschitz kink at S_T = K).
    Writing dot for d/dtheta and lambda(z) = phi(z) / Phi(-z) for the inverse
    Mills ratio, differentiating Phi(-Z_i) = U_i Phi(-a_i) yields

        dot(Z_i) = (lambda(a_i) / lambda(Z_i)) dot(a_i),
        dot(L_i) = dot(L_{i-1}) - lambda(a_i) dot(a_i),    L_i = log W_i.

    Because Z_i > a_i and lambda is strictly increasing, 0 < lambda(a_i)/lambda(Z_i) < 1
    always. For theta = S_0 (dot(X_0) = 1 / S_0):

        dot(a_i) = -dot(X_{i-1}) / s_i,
        dot(X_i) = (1 - lambda(a_i) / lambda(Z_i)) dot(X_{i-1}).

    For theta = sigma (dot(X_0) = 0):

        dot(a_i) = -dot(X_{i-1}) / s_i + (s_i - a_i) / sigma,
        dot(X_i) = (1 - lambda(a_i) / lambda(Z_i)) dot(X_{i-1})
                   + sqrt(dt_i) [(Z_i - s_i) + (lambda(a_i) / lambda(Z_i)) (s_i - a_i)].

    At maturity, product-rule differentiation of W_m (K - S_T)^+ gives unbiased
    delta and vega estimators:

        dot(Y_OSS) = exp(-r T) W_m [(K - S_T)^+ dot(L_m) - S_T 1_{S_T < K} dot(X_m)].

(e) Rao-Blackwellized one-step survival (estimate_oss_conditional) — UNBIASED
    Simulate steps i = 1, ..., m - 1 via one-step survival and integrate the
    final step [t_{m-1}, t_m] in closed form using h(X_{m-1}) and its exact
    derivatives (h_x, h_sigma):

        Y_RB     = exp(-r T) W_{m-1} h(X_{m-1}),
        Delta_RB = exp(-r T) W_{m-1} [h(X_{m-1}) dot_S(L_{m-1}) + h_x(X_{m-1}) dot_S(X_{m-1})],
        Vega_RB  = exp(-r T) W_{m-1} [h(X_{m-1}) dot_sig(L_{m-1})
                                      + h_x(X_{m-1}) dot_sig(X_{m-1}) + h_sig(X_{m-1})].

    This eliminates the terminal kink at K, requires no pilot tuning, is exact
    at m = 1, and strictly reduces variance relative to plain one-step survival.
"""
from dataclasses import dataclass
import math
import numpy as np

from .gbm import GBM, validate_times
from .quadrature import rule as _leggauss


_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI = 1.0 / math.sqrt(math.pi)
_LOG_SQRT2PI = 0.5 * math.log(2.0 * math.pi)
_LOG_HALF = math.log(0.5)
_LOG_P_LOW = math.log(0.02425)


def _erfc_vec(x):
    """Vectorized pure-NumPy erfc(x) via Cody (1969) rational Chebyshev approximation."""
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    x1 = np.atleast_1d(x)
    ax = np.abs(x1)
    out = np.empty_like(x1)

    m1 = ax <= 0.46875
    if np.any(m1):
        z = ax[m1]
        z2 = z * z
        num = (
            (((1.857777061846031526730e-1 * z2 + 3.161123743870565596947e0) * z2
              + 1.138641541510501556495e2) * z2 + 3.774852376853020208137e2) * z2
            + 3.209377589138469472562e3
        )
        den = (
            (((z2 + 2.360129095234412093499e1) * z2 + 2.440246379344441733056e2) * z2
             + 1.282616526077372275645e3) * z2 + 2.844236833439170622273e3
        )
        erf_val = z * num / den
        out[m1] = np.where(x1[m1] >= 0.0, 1.0 - erf_val, 1.0 + erf_val)

    m2 = (~m1) & (ax <= 4.0)
    if np.any(m2):
        z = ax[m2]
        num = (
            (((((((2.15311535474403846343e-8 * z + 5.64188496988670089180e-1) * z
                  + 8.88314979438837594118e0) * z + 6.61191906371416294775e1) * z
                 + 2.98635138197400131132e2) * z + 8.81952221241769090411e2) * z
                + 1.71204761263407058314e3) * z + 2.05107837782607146532e3) * z
            + 1.23033935479799725272e3
        )
        den = (
            (((((((z + 1.57449261107098347253e1) * z + 1.17693950891312499305e2) * z
                  + 5.37181101862009857509e2) * z + 1.62138957456669018874e3) * z
                 + 3.29079923573345962678e3) * z + 4.36261909014324715820e3) * z
                + 3.43936767414372163696e3) * z + 1.23033935480374942043e3
        )
        res = np.exp(-z * z) * (num / den)
        out[m2] = np.where(x1[m2] >= 0.0, res, 2.0 - res)

    m3 = ax > 4.0
    if np.any(m3):
        z = ax[m3]
        y = 1.0 / (z * z)
        num = (
            ((((1.63153871373020978498e-2 * y + 3.05326634961232344035e-1) * y
               + 3.60344899949804439429e-1) * y + 1.25781726111229246204e-1) * y
             + 1.60837851487422766278e-2) * y + 6.58749161529837803157e-4
        )
        den = (
            ((((y + 2.56852019228982242072e0) * y + 1.87295284992346047209e0) * y
              + 5.27905102951428412248e-1) * y + 6.05183413124413191178e-2) * y
            + 2.33520497626869185443e-3
        )
        res = (np.exp(-z * z) / z) * (_INV_SQRTPI - y * num / den)
        out[m3] = np.where(x1[m3] >= 0.0, res, 2.0 - res)

    return out.reshape(x.shape) if not scalar else float(out[0])


def _normal_pdf(z):
    z = np.asarray(z, dtype=float)
    return _INV_SQRT2PI * np.exp(-0.5 * z * z)


def _normal_cdf(z):
    z = np.asarray(z, dtype=float)
    return 0.5 * _erfc_vec(-z / _SQRT2)


def _normal_prob_interval(lower, upper):
    """Accurate P(lower < Z < upper) for Z ~ N(0, 1) with lower <= upper."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    lo_b, hi_b = np.broadcast_arrays(lower, upper)
    pos = (lo_b + hi_b) >= 0.0
    out = np.empty(lo_b.shape, dtype=float)
    if np.any(pos):
        out[pos] = 0.5 * (_erfc_vec(lo_b[pos] / _SQRT2) - _erfc_vec(hi_b[pos] / _SQRT2))
    if np.any(~pos):
        out[~pos] = 0.5 * (_erfc_vec(-hi_b[~pos] / _SQRT2) - _erfc_vec(-lo_b[~pos] / _SQRT2))
    return out


def _inv_mills_and_log_sf(a):
    """Return (lambda(a), log Phi(-a), Phi(-a)) without overflow or underflow.

    Here lambda(a) = phi(a) / Phi(-a) is the standard normal inverse Mills ratio.
    For a < -9, Phi(-a) = 1 and lambda(a) = 0 to float64 precision.
    For a > 7, Laplace's continued fraction avoids 0 / 0 underflow and stays accurate
    to full float64 precision even when Phi(-a) underflows below 1e-308.
    """
    a = np.asarray(a, dtype=float)
    lam = np.zeros_like(a)
    log_sf = np.zeros_like(a)
    sf = np.ones_like(a)
    mid = (a >= -9.0) & (a <= 7.0)
    if np.any(mid):
        am = a[mid]
        s = 0.5 * _erfc_vec(am / _SQRT2)
        sf[mid] = s
        log_sf[mid] = np.log(s)
        lam[mid] = (_INV_SQRT2PI * np.exp(-0.5 * am * am)) / s
    hi = a > 7.0
    if np.any(hi):
        ah = a[hi]
        cf = ah
        for k in range(32, 0, -1):
            cf = ah + k / cf
        lam[hi] = cf
        lsf = -0.5 * ah * ah - _LOG_SQRT2PI - np.log(cf)
        log_sf[hi] = lsf
        sf[hi] = np.exp(lsf)
    return lam, log_sf, sf


def _normal_ppf_lower_from_log_p(log_p, refine=False):
    """Compute Phi^{-1}(exp(log_p)) <= 0 for log_p <= log(0.5) via Acklam's approximation.

    Acklam's minimax rational approximation has max absolute error ~1.15e-9.
    Set refine=True for one Halley step to reach full float64 (~1e-15) precision.
    """
    log_p = np.asarray(log_p, dtype=float)
    out = np.empty_like(log_p)
    tail = log_p < _LOG_P_LOW
    if np.any(tail):
        lp = log_p[tail]
        r = np.sqrt(-2.0 * lp)
        num = (
            ((((-7.784894002430293e-03 * r - 3.223964580411365e-01) * r
               - 2.400758277161838e+00) * r - 2.549732539343734e+00) * r
             + 4.374664141464968e+00) * r + 2.938163982698783e+00
        )
        den = (
            (((7.784695709041462e-03 * r + 3.224671290700398e-01) * r
              + 2.445134137142996e+00) * r + 3.754408661907416e+00) * r + 1.0
        )
        z = num / den
        if refine:
            y = -z
            lam, lsf, _ = _inv_mills_and_log_sf(y)
            u = (lsf - lp) / (-lam)
            z = -(y - u / (1.0 - 0.5 * u * (lam - y)))
        out[tail] = z

    mid = ~tail
    if np.any(mid):
        p = np.exp(log_p[mid])
        q = p - 0.5
        r = q * q
        z = (
            (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r
                - 2.759285104469687e+02) * r + 1.383577518672690e+02) * r
              - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q
            / (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r
                  - 1.556989798598866e+02) * r + 6.680131188771972e+01) * r
                - 1.328068155288572e+01) * r + 1.0)
        )
        if refine:
            e = 0.5 * _erfc_vec(-z / _SQRT2) - p
            u = e / (_INV_SQRT2PI * np.exp(-0.5 * z * z))
            z = z - u / (1.0 + 0.5 * z * u)
        out[mid] = z
    return out


def _sample_lower_truncated_normal(a, u, log_u, log_sf_a, sf_a):
    """Draw Z | Z > a solving Phi(-Z) = u * Phi(-a) for u in (0, 1), without cancellation."""
    log_q = log_u + log_sf_a
    z = np.empty_like(a)
    upper = log_q <= _LOG_HALF  # Phi(-Z) <= 0.5 <=> Z >= 0
    if np.any(upper):
        z[upper] = -_normal_ppf_lower_from_log_p(log_q[upper], refine=False)
    lower = ~upper              # Phi(-Z) > 0.5 <=> Z < 0, so a < 0 and Phi(a) < 0.5
    if np.any(lower):
        # Phi(Z) = 1 - u * Phi(-a) = Phi(a) + (1 - u) * Phi(-a), sum of two positive terms.
        al = a[lower]
        sfl = sf_a[lower]
        phi_a = np.where(al >= -2.0, 1.0 - sfl, 0.0)
        deep = (al >= -9.0) & (al < -2.0)
        if np.any(deep):
            phi_a[deep] = 0.5 * _erfc_vec(-al[deep] / _SQRT2)
        p_lower = phi_a + (1.0 - u[lower]) * sfl
        z[lower] = _normal_ppf_lower_from_log_p(np.log(p_lower), refine=False)
    return z


@dataclass(frozen=True)
class DownAndOutPut:
    """Discretely monitored down-and-out European put."""
    strike: float
    barrier: float
    monitoring_times: tuple
    maturity: float

    def __post_init__(self):
        times = validate_times(self.monitoring_times)
        if not math.isfinite(self.strike) or self.strike <= 0:
            raise ValueError("Strike must be finite and positive.")
        if not math.isfinite(self.barrier) or self.barrier <= 0:
            raise ValueError("Barrier must be finite and positive.")
        if self.barrier >= self.strike:
            raise ValueError("Barrier must be strictly below strike.")
        if not math.isfinite(self.maturity) or self.maturity <= 0 or times[-1] != self.maturity:
            raise ValueError("The final monitoring time must equal the finite positive maturity.")
        object.__setattr__(self, "monitoring_times", tuple(float(t) for t in times))


@dataclass(frozen=True)
class BarrierReference:
    price: float
    delta: float
    gamma: float
    vega: float
    survival_probability: float
    refinement: float
    grid_points: int


@dataclass(frozen=True)
class NaivePathwiseBiasReference:
    """Exact omitted boundary terms (True Greek - E[Naive Pathwise])."""
    true_delta: float
    expected_naive_delta: float
    missing_delta: float
    true_vega: float
    expected_naive_vega: float
    missing_vega: float
    refinement: float


@dataclass(frozen=True)
class BarrierGreekEstimate:
    method: str
    price: float
    price_se: float
    delta: float
    delta_se: float
    vega: float
    vega_se: float
    independent_samples: int
    path_evaluations: int
    step_evaluations: int
    bump_spot: float | None = None
    bump_vol: float | None = None


@dataclass(frozen=True)
class FDBumpPilot:
    """Pilot-selected central finite-difference bump sizes (frozen before evaluation)."""
    bump_spot: float
    bump_vol: float
    pilot_paths: int
    target_paths: int
    seed: int
    spot_candidates: tuple
    vol_candidates: tuple
    spot_predicted_rmse: tuple
    vol_predicted_rmse: tuple


class _VectorMoments:
    """Welford / parallel moments for a fixed number of scalar columns."""
    def __init__(self, columns):
        self.n = 0
        self.mean = np.zeros(columns, dtype=float)
        self.m2 = np.zeros(columns, dtype=float)

    def update(self, *arrays):
        cols = [np.asarray(a, dtype=float) for a in arrays]
        n = len(cols[0])
        if n == 0:
            return
        block_mean = np.array([c.mean() for c in cols], dtype=float)
        block_m2 = np.array(
            [float(np.dot(c - m, c - m)) for c, m in zip(cols, block_mean)],
            dtype=float,
        )
        delta = block_mean - self.mean
        total = self.n + n
        self.m2 += block_m2 + delta * delta * (self.n * n / total)
        self.mean += delta * (n / total)
        self.n = total

    def standard_errors(self):
        var = np.maximum(self.m2 / (self.n - 1), 0.0)
        return np.sqrt(var / self.n)


def _validate_model_contract(model, contract):
    if not isinstance(model, GBM):
        raise TypeError("Model must be a GBM instance.")
    if not isinstance(contract, DownAndOutPut):
        raise TypeError("Contract must be a DownAndOutPut instance.")
    if model.spot <= contract.barrier:
        raise ValueError("Spot must be strictly above the barrier.")


def _validate_count(n, name, minimum=2):
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


def _final_step_values(log_spot, strike, barrier, carry, sigma, dt):
    """Undiscounted E[(K - S_T)^+ 1_{S_T > B} | log S_{t_{m-1}} = x] and derivatives."""
    x = np.asarray(log_spot, dtype=float)
    s = sigma * math.sqrt(dt)
    mu = (carry - 0.5 * sigma * sigma) * dt
    z_b = (math.log(barrier) - x - mu) / s
    z_k = (math.log(strike) - x - mu) / s

    p_k = _normal_prob_interval(z_b, z_k)
    p_s = _normal_prob_interval(z_b - s, z_k - s)
    fwd = np.exp(x + carry * dt)
    phi_b = _normal_pdf(z_b)
    phi_k = _normal_pdf(z_k)

    value = strike * p_k - fwd * p_s
    # d/dx h(x): K phi(z_k) terms cancel; B < K leaves the jump term (K - B) phi(z_b) / s.
    d_x = -fwd * p_s + ((strike - barrier) / s) * phi_b
    d2_x_minus_d_x = (
        (strike / s) * (phi_k - phi_b) + ((strike - barrier) / (s * s)) * z_b * phi_b
    )
    # d/dsigma h(x): smooth BS vega term plus boundary-shift term at z_b.
    root_dt = math.sqrt(dt)
    d_sigma = strike * root_dt * (phi_k - phi_b) + ((strike - barrier) / sigma) * z_b * phi_b
    surv = _normal_cdf(-z_b)
    return value, d_x, d2_x_minus_d_x, d_sigma, surv


def _composite_gl_grid(lower, upper, panel_width, order):
    """Composite Gauss-Legendre nodes and weights on [lower, upper]."""
    span = upper - lower
    n_panels = max(1, int(math.ceil(span / panel_width)))
    edges = np.linspace(lower, upper, n_panels + 1)
    gl_nodes, gl_weights = _leggauss(order)
    half = 0.5 * (edges[1:] - edges[:-1])
    mid = 0.5 * (edges[1:] + edges[:-1])
    nodes = (mid[:, None] + half[:, None] * gl_nodes[None, :]).ravel()
    weights = (half[:, None] * gl_weights[None, :]).ravel()
    return nodes, weights


def _solve_reference(model, contract, points_per_sd, width, order):
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    sigma = model.volatility
    carry = model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)
    m = len(dt)
    x0 = math.log(model.spot)
    log_b = math.log(contract.barrier)

    if m == 1:
        val, dx, d2x_dx, dsig, surv = _final_step_values(
            x0, contract.strike, contract.barrier, carry, sigma, float(dt[0])
        )
        return dict(
            price=float(discount * val),
            delta=float(discount * dx / model.spot),
            gamma=float(discount * d2x_dx / (model.spot * model.spot)),
            vega=float(discount * dsig),
            survival_probability=float(surv),
            grid_points=0,
        )

    drifts = (carry - 0.5 * sigma * sigma) * dt
    sds = sigma * np.sqrt(dt)
    cum_mean = np.cumsum(drifts[:-1])
    prev_sd = sigma * math.sqrt(float(contract.monitoring_times[-2]))
    lower = max(log_b, x0 + min(0.0, float(cum_mean.min())) - width * prev_sd)
    upper = max(
        x0 + max(0.0, float(cum_mean.max())) + width * prev_sd,
        lower + 2.0 * prev_sd,
    )
    panel_width = (order / points_per_sd) * float(sds.min())
    nodes, weights = _composite_gl_grid(lower, upper, panel_width, order)

    z1 = (nodes - x0 - drifts[0]) / sds[0]
    p = _normal_pdf(z1) / sds[0]
    p_x0 = (z1 / sds[0]) * p
    p_x0x0 = ((z1 * z1 - 1.0) / (sds[0] * sds[0])) * p
    p_sig = ((z1 * z1 - 1.0) / sigma - z1 * math.sqrt(float(dt[0]))) * p
    state = np.column_stack((p, p_x0, p_x0x0, p_sig))

    uniform_steps = bool(np.allclose(dt[1:-1], dt[1], rtol=1e-12, atol=0.0)) if m > 2 else False
    if uniform_steps:
        dt_k = float(dt[1])
        s_k = float(sds[1])
        mu_k = float(drifts[1])
        root_dt_k = math.sqrt(dt_k)
        z = (nodes[:, None] - nodes[None, :] - mu_k) / s_k
        kernel = (_normal_pdf(z) / s_k) * weights[None, :]
        kernel_sig = kernel * ((z * z - 1.0) / sigma - z * root_dt_k)
        for _ in range(1, m - 1):
            p_prev = state[:, 0]
            state = kernel @ state
            state[:, 3] += kernel_sig @ p_prev
    else:
        for j in range(1, m - 1):
            dt_k = float(dt[j])
            s_k = float(sds[j])
            mu_k = float(drifts[j])
            root_dt_k = math.sqrt(dt_k)
            z = (nodes[:, None] - nodes[None, :] - mu_k) / s_k
            kernel = (_normal_pdf(z) / s_k) * weights[None, :]
            p_prev = state[:, 0]
            next_state = kernel @ state
            next_state[:, 3] += (kernel * ((z * z - 1.0) / sigma - z * root_dt_k)) @ p_prev
            state = next_state

    h, _, _, h_sig, surv_last = _final_step_values(
        nodes, contract.strike, contract.barrier, carry, sigma, float(dt[-1])
    )
    wh = weights * h
    price = discount * float(np.dot(wh, state[:, 0]))
    delta = discount * float(np.dot(wh, state[:, 1])) / model.spot
    gamma = discount * float(np.dot(wh, state[:, 2] - state[:, 1])) / (model.spot * model.spot)
    vega = discount * (
        float(np.dot(weights * h_sig, state[:, 0])) + float(np.dot(wh, state[:, 3]))
    )
    survival_prob = float(np.dot(weights * surv_last, state[:, 0]))
    return dict(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        survival_probability=survival_prob,
        grid_points=len(nodes),
    )


def barrier_put_reference(model, contract, *, points_per_sd=4.0, width=10.0, order=16):
    """Deterministic price, delta, gamma and vega by composite Gauss-Legendre recursion."""
    _validate_model_contract(model, contract)
    if not points_per_sd >= 1.0 or not width > 0.0:
        raise ValueError("Use points_per_sd >= 1 and a positive width.")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 4:
        raise ValueError("Gauss-Legendre order must be an integer of at least 4.")
    coarse = _solve_reference(model, contract, float(points_per_sd), float(width), int(order))
    fine = _solve_reference(
        model, contract, 1.5 * float(points_per_sd), float(width) + 1.0, int(order)
    )
    refinement = max(
        abs(fine[key] - coarse[key]) for key in ("price", "delta", "gamma", "vega")
    )
    return BarrierReference(refinement=refinement, **fine)


def _solve_boundary_terms(model, contract, points_per_sd, width, order):
    """Compute exact omitted boundary terms sum_j exp(-r t_j) p_j(b^+) v_j(b^+)."""
    times = np.asarray(contract.monitoring_times, dtype=float)
    dt = np.diff(times, prepend=0.0)
    sigma = model.volatility
    carry = model.rate - model.dividend
    m = len(dt)
    x0 = math.log(model.spot)
    log_b = math.log(contract.barrier)
    drifts = (carry - 0.5 * sigma * sigma) * dt
    sds = sigma * np.sqrt(dt)
    c_sig = (log_b - x0 - (carry + 0.5 * sigma * sigma) * times) / sigma

    if m == 1:
        p_b = np.array([float(_normal_pdf((log_b - x0 - drifts[0]) / sds[0]) / sds[0])])
        v_b = np.array([contract.strike - contract.barrier])
    else:
        cum_mean = np.cumsum(drifts[:-1])
        prev_sd = sigma * math.sqrt(float(times[-2]))
        lower = max(log_b, x0 + min(0.0, float(cum_mean.min())) - width * prev_sd)
        upper = max(
            x0 + max(0.0, float(cum_mean.max())) + width * prev_sd,
            lower + 2.0 * prev_sd,
        )
        panel_width = (order / points_per_sd) * float(sds.min())
        nodes, weights = _composite_gl_grid(lower, upper, panel_width, order)

        # Forward densities at the barrier p_j(b^+), j = 1, ..., m.
        p_b = np.empty(m, dtype=float)
        p_b[0] = float(_normal_pdf((log_b - x0 - drifts[0]) / sds[0]) / sds[0])
        p = _normal_pdf((nodes - x0 - drifts[0]) / sds[0]) / sds[0]

        uniform_mid = bool(np.allclose(dt[1:-1], dt[1], rtol=1e-12, atol=0.0)) if m > 2 else False
        fwd_kernel = None
        bwd_kernel = None
        if uniform_mid:
            s_k, mu_k = float(sds[1]), float(drifts[1])
            raw = _normal_pdf((nodes[:, None] - nodes[None, :] - mu_k) / s_k) / s_k
            fwd_kernel = raw * weights[None, :]
            bwd_kernel = raw.T * weights[None, :]

        for j in range(1, m):
            s_j, mu_j = float(sds[j]), float(drifts[j])
            row_b = (_normal_pdf((log_b - nodes - mu_j) / s_j) / s_j) * weights
            p_b[j] = float(np.dot(row_b, p))
            if j < m - 1:
                if uniform_mid:
                    p = fwd_kernel @ p
                else:
                    k_j = (_normal_pdf((nodes[:, None] - nodes[None, :] - mu_j) / s_j) / s_j) * weights[None, :]
                    p = k_j @ p

        # Backward continuation values at the barrier v_j(b^+), j = m, ..., 1.
        v_b = np.empty(m, dtype=float)
        v_b[m - 1] = contract.strike - contract.barrier
        disc_last = math.exp(-model.rate * float(dt[-1]))
        v = disc_last * _final_step_values(
            nodes, contract.strike, contract.barrier, carry, sigma, float(dt[-1])
        )[0]
        v_b[m - 2] = disc_last * float(
            _final_step_values(log_b, contract.strike, contract.barrier, carry, sigma, float(dt[-1]))[0]
        )
        for j in range(m - 3, -1, -1):
            s_next, mu_next = float(sds[j + 1]), float(drifts[j + 1])
            disc_next = math.exp(-model.rate * float(dt[j + 1]))
            col_b = (_normal_pdf((nodes - log_b - mu_next) / s_next) / s_next) * weights
            v_b[j] = disc_next * float(np.dot(col_b, v))
            if uniform_mid:
                v = disc_next * (bwd_kernel @ v)
            else:
                k_bwd = (
                    (_normal_pdf((nodes[:, None] - nodes[None, :] - mu_next) / s_next) / s_next).T
                    * weights[None, :]
                )
                v = disc_next * (k_bwd @ v)

    terms = np.exp(-model.rate * times) * p_b * v_b
    missing_delta = float(np.sum(terms) / model.spot)
    missing_vega = float(np.sum(terms * c_sig))
    return missing_delta, missing_vega


def naive_pathwise_bias_reference(model, contract, *, points_per_sd=4.0, width=10.0, order=16):
    """Exact omitted boundary terms (True Greek - E[Naive Pathwise]) for delta and vega."""
    ref = barrier_put_reference(
        model, contract, points_per_sd=points_per_sd, width=width, order=order
    )
    coarse_d, coarse_v = _solve_boundary_terms(
        model, contract, float(points_per_sd), float(width), int(order)
    )
    fine_d, fine_v = _solve_boundary_terms(
        model, contract, 1.5 * float(points_per_sd), float(width) + 1.0, int(order)
    )
    refinement = max(ref.refinement, abs(fine_d - coarse_d), abs(fine_v - coarse_v))
    return NaivePathwiseBiasReference(
        true_delta=ref.delta,
        expected_naive_delta=ref.delta - fine_d,
        missing_delta=fine_d,
        true_vega=ref.vega,
        expected_naive_vega=ref.vega - fine_v,
        missing_vega=fine_v,
        refinement=refinement,
    )


def continuous_down_and_out_put(model, contract, *, bgk_shift=False):
    """Closed-form continuous down-and-out put (optionally with BGK discrete shift).

    Broadie, Glasserman and Kou (1997) shift a lower barrier by
    exp(-beta * sigma * sqrt(T / m)) with beta = -zeta(1/2) / sqrt(2 pi).
    """
    _validate_model_contract(model, contract)
    barrier = contract.barrier
    if bgk_shift:
        beta = 0.5825971579390107
        dt_avg = contract.maturity / len(contract.monitoring_times)
        barrier = barrier * math.exp(-beta * model.volatility * math.sqrt(dt_avg))
    carry = model.rate - model.dividend
    sigma = model.volatility
    discount = math.exp(-model.rate * contract.maturity)
    lam = 2.0 * carry / (sigma * sigma) - 1.0
    v_direct = _final_step_values(
        math.log(model.spot), contract.strike, barrier, carry, sigma, contract.maturity
    )[0]
    v_reflected = _final_step_values(
        math.log(barrier * barrier / model.spot),
        contract.strike,
        barrier,
        carry,
        sigma,
        contract.maturity,
    )[0]
    return float(discount * (v_direct - ((barrier / model.spot) ** lam) * v_reflected))


def _simulate_gbm_log_min_and_terminal(dt, carry, sigma, z):
    """Simulate log(S_T / S_0), min_i log(S_{t_i} / S_0), and W_T from standard normals z."""
    root_dt = np.sqrt(dt)
    mu = (carry - 0.5 * sigma * sigma) * dt
    s = sigma * root_dt
    n, m = z.shape
    log_rel = np.zeros(n, dtype=float)
    min_log_rel = np.full(n, np.inf, dtype=float)
    brownian = np.zeros(n, dtype=float)
    for i in range(m):
        zi = z[:, i]
        brownian += root_dt[i] * zi
        log_rel += mu[i] + s[i] * zi
        np.minimum(min_log_rel, log_rel, out=min_log_rel)
    return log_rel, min_log_rel, brownian


def estimate_naive_pathwise(model, contract, *, n_paths, seed, block_size=4096):
    """Naive pathwise price, delta and vega (biased: omits barrier-crossing terms)."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m = len(dt)
    carry = model.rate - model.dividend
    sigma = model.volatility
    discount = math.exp(-model.rate * contract.maturity)
    log_s0 = math.log(model.spot)
    log_b_rel = math.log(contract.barrier / model.spot)
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)

    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        z = rng.standard_normal((n, m))
        log_rel, min_log_rel, w_t = _simulate_gbm_log_min_and_terminal(dt, carry, sigma, z)
        alive = min_log_rel > log_b_rel
        s_t = np.exp(log_s0 + log_rel)
        itm_alive = alive & (s_t < contract.strike)
        payoff = np.where(itm_alive, discount * (contract.strike - s_t), 0.0)
        delta = np.where(itm_alive, -discount * (s_t / model.spot), 0.0)
        vega = np.where(itm_alive, -discount * s_t * (w_t - sigma * contract.maturity), 0.0)
        moments.update(payoff, delta, vega)

    ses = moments.standard_errors()
    return BarrierGreekEstimate(
        method="naive_pathwise",
        price=float(moments.mean[0]),
        price_se=float(ses[0]),
        delta=float(moments.mean[1]),
        delta_se=float(ses[1]),
        vega=float(moments.mean[2]),
        vega_se=float(ses[2]),
        independent_samples=int(n_paths),
        path_evaluations=int(n_paths),
        step_evaluations=int(n_paths) * m,
    )


def estimate_likelihood_ratio(model, contract, *, n_paths, seed, block_size=4096):
    """Unbiased likelihood-ratio (score function) estimator for price, delta and vega."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    root_dt = np.sqrt(dt)
    m = len(dt)
    carry = model.rate - model.dividend
    sigma = model.volatility
    mu = (carry - 0.5 * sigma * sigma) * dt
    s = sigma * root_dt
    discount = math.exp(-model.rate * contract.maturity)
    log_s0 = math.log(model.spot)
    log_b_rel = math.log(contract.barrier / model.spot)
    inv_s0_s1 = 1.0 / (model.spot * float(s[0]))
    inv_sigma = 1.0 / sigma
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)

    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        z = rng.standard_normal((n, m))
        log_rel = np.zeros(n, dtype=float)
        min_log_rel = np.full(n, np.inf, dtype=float)
        w_t = np.zeros(n, dtype=float)
        sum_z2_minus_1 = np.zeros(n, dtype=float)
        for i in range(m):
            zi = z[:, i]
            w_t += root_dt[i] * zi
            sum_z2_minus_1 += zi * zi - 1.0
            log_rel += mu[i] + s[i] * zi
            np.minimum(min_log_rel, log_rel, out=min_log_rel)
        alive = min_log_rel > log_b_rel
        s_t = np.exp(log_s0 + log_rel)
        payoff = np.where(alive & (s_t < contract.strike), discount * (contract.strike - s_t), 0.0)
        score_delta = z[:, 0] * inv_s0_s1
        score_vega = sum_z2_minus_1 * inv_sigma - w_t
        moments.update(payoff, payoff * score_delta, payoff * score_vega)

    ses = moments.standard_errors()
    return BarrierGreekEstimate(
        method="likelihood_ratio",
        price=float(moments.mean[0]),
        price_se=float(ses[0]),
        delta=float(moments.mean[1]),
        delta_se=float(ses[1]),
        vega=float(moments.mean[2]),
        vega_se=float(ses[2]),
        independent_samples=int(n_paths),
        path_evaluations=int(n_paths),
        step_evaluations=int(n_paths) * m,
    )


def _fd_payoff_at_spot(spot, strike, barrier, discount, log_rel, min_log_rel):
    alive = min_log_rel > math.log(barrier / spot)
    s_t = spot * np.exp(log_rel)
    return np.where(alive & (s_t < strike), discount * (strike - s_t), 0.0)


def _fd_payoff_at_vol(model, contract, sigma, dt, z):
    carry = model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)
    log_rel, min_log_rel, _ = _simulate_gbm_log_min_and_terminal(dt, carry, sigma, z)
    return _fd_payoff_at_spot(
        model.spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel
    )


def tune_central_fd(
    model,
    contract,
    *,
    target_paths,
    pilot_paths=8192,
    seed=0,
    spot_rel_grid=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3.5e-2, 5e-2, 8e-2),
    vol_grid=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 7e-2),
    block_size=4096,
):
    """Select central-FD spot and vol bump sizes on an independent pilot stream.

    Uses the jump-payoff MSE model MSE_n(h) = C_B^2 h^4 + Var(D_FD(h)) / n.
    On common random numbers, C_B is estimated from the paired difference
    between the largest and mid-ladder bumps, with its paired sampling variance
    subtracted from C_B^2 to avoid mistaking pilot noise for curvature. To guard
    against rare-flip degeneracy at tiny bumps, the pilot variance at each bump
    is floored by 0.5 * C_V / h using C_V = median(h * var) from the upper half
    of the ladder. Never accesses the deterministic reference.
    """
    _validate_model_contract(model, contract)
    _validate_count(target_paths, "Target paths")
    _validate_count(pilot_paths, "Pilot paths")
    _validate_count(block_size, "Block size", 1)

    max_spot_h = 0.8 * (model.spot - contract.barrier)
    spot_candidates = tuple(
        sorted(set(model.spot * r for r in spot_rel_grid if model.spot * r <= max_spot_h))
    )
    if len(spot_candidates) < 3:
        spot_candidates = tuple(
            max_spot_h * frac for frac in (0.05, 0.125, 0.25, 0.5, 0.75, 1.0)
        )
    elif spot_candidates[-1] < 0.75 * max_spot_h:
        spot_candidates = spot_candidates + (max_spot_h,)

    max_vol_h = 0.4 * model.volatility
    vol_candidates = tuple(sorted(set(h for h in vol_grid if 0.0 < h <= max_vol_h)))
    if len(vol_candidates) < 3:
        vol_candidates = tuple(
            max_vol_h * frac for frac in (0.05, 0.125, 0.25, 0.5, 0.75, 1.0)
        )

    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m = len(dt)
    carry = model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)
    rng = np.random.default_rng(seed)

    ns = len(spot_candidates)
    nv = len(vol_candidates)
    idx_s_hi, idx_s_lo = ns - 1, max(0, ns - 2)
    idx_v_hi, idx_v_lo = nv - 1, max(0, nv - 2)
    spot_moments = _VectorMoments(ns + 1)  # extra column for paired diff (hi - lo)
    vol_moments = _VectorMoments(nv + 1)

    for start in range(0, pilot_paths, block_size):
        n = min(block_size, pilot_paths - start)
        z = rng.standard_normal((n, m))
        log_rel, min_log_rel, _ = _simulate_gbm_log_min_and_terminal(
            dt, carry, model.volatility, z
        )
        spot_cols = []
        for h in spot_candidates:
            y_up = _fd_payoff_at_spot(
                model.spot + h, contract.strike, contract.barrier, discount, log_rel, min_log_rel
            )
            y_dn = _fd_payoff_at_spot(
                model.spot - h, contract.strike, contract.barrier, discount, log_rel, min_log_rel
            )
            spot_cols.append((y_up - y_dn) / (2.0 * h))
        spot_cols.append(spot_cols[idx_s_hi] - spot_cols[idx_s_lo])
        spot_moments.update(*spot_cols)

        vol_cols = []
        for h in vol_candidates:
            y_up = _fd_payoff_at_vol(model, contract, model.volatility + h, dt, z)
            y_dn = _fd_payoff_at_vol(model, contract, model.volatility - h, dt, z)
            vol_cols.append((y_up - y_dn) / (2.0 * h))
        vol_cols.append(vol_cols[idx_v_hi] - vol_cols[idx_v_lo])
        vol_moments.update(*vol_cols)

    def _pick_bump(candidates, moments, idx_hi, idx_lo):
        hs = np.asarray(candidates, dtype=float)
        variances = np.maximum(moments.m2[:-1] / (moments.n - 1), 0.0)
        denom = hs[idx_hi] ** 2 - hs[idx_lo] ** 2
        c_b = moments.mean[-1] / denom
        var_c_b = max(moments.m2[-1] / (moments.n - 1), 0.0) / (moments.n * denom * denom)
        # Subtract paired sampling variance from c_b^2, retaining a conservative
        # 0.25 * var_c_b floor so undetected curvature does not jump to h_max.
        c_b_sq = max(0.25 * var_c_b, c_b * c_b - var_c_b)
        half = len(hs) // 2
        c_v = float(np.median(hs[half:] * variances[half:]))
        var_model = np.maximum(variances, 0.5 * c_v / hs)
        pred_mse = c_b_sq * (hs ** 4) + var_model / target_paths
        best = int(np.argmin(pred_mse))
        return float(hs[best]), tuple(float(math.sqrt(x)) for x in pred_mse)

    best_spot, spot_rmse = _pick_bump(spot_candidates, spot_moments, idx_s_hi, idx_s_lo)
    best_vol, vol_rmse = _pick_bump(vol_candidates, vol_moments, idx_v_hi, idx_v_lo)
    return FDBumpPilot(
        bump_spot=best_spot,
        bump_vol=best_vol,
        pilot_paths=int(pilot_paths),
        target_paths=int(target_paths),
        seed=seed,
        spot_candidates=spot_candidates,
        vol_candidates=vol_candidates,
        spot_predicted_rmse=spot_rmse,
        vol_predicted_rmse=vol_rmse,
    )


def estimate_central_fd(
    model, contract, *, n_paths, seed, bump_spot, bump_vol, block_size=4096
):
    """Central finite differences with common random numbers for price, delta and vega."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    if not (math.isfinite(bump_spot) and 0.0 < bump_spot < model.spot - contract.barrier):
        raise ValueError("bump_spot must satisfy 0 < bump_spot < spot - barrier.")
    if not (math.isfinite(bump_vol) and 0.0 < bump_vol < model.volatility):
        raise ValueError("bump_vol must satisfy 0 < bump_vol < volatility.")

    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m = len(dt)
    carry = model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)

    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        z = rng.standard_normal((n, m))
        log_rel, min_log_rel, _ = _simulate_gbm_log_min_and_terminal(
            dt, carry, model.volatility, z
        )
        y0 = _fd_payoff_at_spot(
            model.spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel
        )
        y_s_up = _fd_payoff_at_spot(
            model.spot + bump_spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel
        )
        y_s_dn = _fd_payoff_at_spot(
            model.spot - bump_spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel
        )
        delta = (y_s_up - y_s_dn) / (2.0 * bump_spot)

        y_v_up = _fd_payoff_at_vol(model, contract, model.volatility + bump_vol, dt, z)
        y_v_dn = _fd_payoff_at_vol(model, contract, model.volatility - bump_vol, dt, z)
        vega = (y_v_up - y_v_dn) / (2.0 * bump_vol)
        moments.update(y0, delta, vega)

    ses = moments.standard_errors()
    return BarrierGreekEstimate(
        method="central_fd",
        price=float(moments.mean[0]),
        price_se=float(ses[0]),
        delta=float(moments.mean[1]),
        delta_se=float(ses[1]),
        vega=float(moments.mean[2]),
        vega_se=float(ses[2]),
        independent_samples=int(n_paths),
        path_evaluations=5 * int(n_paths),
        step_evaluations=3 * int(n_paths) * m,
        bump_spot=float(bump_spot),
        bump_vol=float(bump_vol),
    )


def _oss_propagate(model, contract, dt, n, rng):
    """Propagate Glasserman-Staum one-step survival state and (S_0, sigma) sensitivities.

    Draws one column of uniforms per step so working memory stays O(n) rather
    than O(n * m).
    """
    steps = len(dt)
    sigma = model.volatility
    inv_sigma = 1.0 / sigma
    carry = model.rate - model.dividend
    log_b = math.log(contract.barrier)
    root_dt = np.sqrt(dt)
    mu = (carry - 0.5 * sigma * sigma) * dt
    s = sigma * root_dt
    eps = 2.0 ** -53

    x = np.full(n, math.log(model.spot), dtype=float)
    dx_s = np.full(n, 1.0 / model.spot, dtype=float)
    dx_v = np.zeros(n, dtype=float)
    log_w = np.zeros(n, dtype=float)
    dlogw_s = np.zeros(n, dtype=float)
    dlogw_v = np.zeros(n, dtype=float)

    for i in range(steps):
        si = float(s[i])
        inv_si = 1.0 / si
        mui = float(mu[i])
        rdi = float(root_dt[i])

        a = (log_b - x - mui) * inv_si
        da_s = -dx_s * inv_si
        da_v = -dx_v * inv_si + (si - a) * inv_sigma

        lam_a, log_sf_a, sf_a = _inv_mills_and_log_sf(a)
        log_w += log_sf_a
        dlogw_s -= lam_a * da_s
        dlogw_v -= lam_a * da_v

        ui = np.clip(rng.random(n), eps, 1.0 - eps)
        log_ui = np.log(ui)
        z = _sample_lower_truncated_normal(a, ui, log_ui, log_sf_a, sf_a)
        # Since Phi(-z) = u * Phi(-a), lambda(a)/lambda(z) = u * phi(a)/phi(z)
        # = exp(log u + 0.5 * (z - a) * (z + a)), avoiding a second erfc call.
        ratio = np.where(
            lam_a > 0.0,
            np.exp(np.minimum(log_ui + 0.5 * (z - a) * (z + a), 0.0)),
            0.0,
        )
        one_minus_ratio = 1.0 - ratio

        x = x + mui + si * z
        dx_s = one_minus_ratio * dx_s
        dx_v = one_minus_ratio * dx_v + rdi * ((z - si) + ratio * (si - a))

    return x, dx_s, dx_v, np.exp(log_w), dlogw_s, dlogw_v


def estimate_one_step_survival(model, contract, *, n_paths, seed, block_size=4096):
    """Glasserman-Staum (2001) one-step survival with exact pathwise delta and vega."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m = len(dt)
    discount = math.exp(-model.rate * contract.maturity)
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)

    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        x, dx_s, dx_v, w, dlogw_s, dlogw_v = _oss_propagate(model, contract, dt, n, rng)
        s_t = np.exp(x)
        itm = s_t < contract.strike
        intrinsic = np.where(itm, contract.strike - s_t, 0.0)
        dw = discount * w
        payoff = dw * intrinsic
        delta = dw * (intrinsic * dlogw_s - np.where(itm, s_t * dx_s, 0.0))
        vega = dw * (intrinsic * dlogw_v - np.where(itm, s_t * dx_v, 0.0))
        moments.update(payoff, delta, vega)

    ses = moments.standard_errors()
    return BarrierGreekEstimate(
        method="one_step_survival",
        price=float(moments.mean[0]),
        price_se=float(ses[0]),
        delta=float(moments.mean[1]),
        delta_se=float(ses[1]),
        vega=float(moments.mean[2]),
        vega_se=float(ses[2]),
        independent_samples=int(n_paths),
        path_evaluations=int(n_paths),
        step_evaluations=int(n_paths) * m,
    )


def estimate_oss_conditional(model, contract, *, n_paths, seed, block_size=4096):
    """One-step survival on steps 1..m-1 with exact closed-form final step (Rao-Blackwell)."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m = len(dt)
    carry = model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)

    if m == 1:
        val, dx, _, dsig, _ = _final_step_values(
            math.log(model.spot),
            contract.strike,
            contract.barrier,
            carry,
            model.volatility,
            float(dt[0]),
        )
        return BarrierGreekEstimate(
            method="oss_conditional",
            price=float(discount * val),
            price_se=0.0,
            delta=float(discount * dx / model.spot),
            delta_se=0.0,
            vega=float(discount * dsig),
            vega_se=0.0,
            independent_samples=int(n_paths),
            path_evaluations=int(n_paths),
            step_evaluations=int(n_paths),
        )

    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)
    dt_last = float(dt[-1])

    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths - start)
        x, dx_s, dx_v, w, dlogw_s, dlogw_v = _oss_propagate(model, contract, dt[:-1], n, rng)
        h, h_x, _, h_sig, _ = _final_step_values(
            x, contract.strike, contract.barrier, carry, model.volatility, dt_last
        )
        dw = discount * w
        payoff = dw * h
        delta = dw * (h * dlogw_s + h_x * dx_s)
        vega = dw * (h * dlogw_v + h_x * dx_v + h_sig)
        moments.update(payoff, delta, vega)

    ses = moments.standard_errors()
    return BarrierGreekEstimate(
        method="oss_conditional",
        price=float(moments.mean[0]),
        price_se=float(ses[0]),
        delta=float(moments.mean[1]),
        delta_se=float(ses[1]),
        vega=float(moments.mean[2]),
        vega_se=float(ses[2]),
        independent_samples=int(n_paths),
        path_evaluations=int(n_paths),
        step_evaluations=int(n_paths) * m,
    )
