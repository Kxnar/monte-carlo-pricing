"""Discretely monitored down-and-out European put under GBM: reference and Greek estimators.

Contract: pays exp(-r T) (K - S_T)^+ prod_{i=1}^m 1_{S_{t_i} > B} for 0 < B < min(S_0, K).
Full derivations of the deterministic recursion, omitted boundary terms, FD trade-off,
likelihood-ratio scores and Glasserman-Staum recursions live in docs/BARRIER_GREEKS.md.

Deterministic reference:
- barrier_put_reference: composite Gauss-Legendre recursion on the survival density of
  log S with closed-form final step, differentiating under the integral for delta, gamma
  and vega. `refinement` is a deterministic grid diagnostic, not a standard error.
- naive_pathwise_bias_reference: exact omitted boundary terms (True Greek - E[Naive PW]).
- continuous_down_and_out_put: reflection-principle closed form (optional BGK shift).

Monte Carlo estimators (one independent observation = one path or CRN path tuple):
- estimate_naive_pathwise: biased (omits barrier-crossing Dirac terms).
- tune_central_fd / estimate_central_fd: biased CRN central differences (Var ~ 1/h,
  optimal RMSE ~ n^{-2/5}; bump sizes selected on an independent pilot stream).
- estimate_likelihood_ratio: unbiased score function; delta and vega variances grow O(m).
- estimate_one_step_survival: Glasserman-Staum (2001) conditional survival sampling with
  smooth pathwise differentiation (unbiased up to normal-inverse precision; see docs).
- estimate_oss_conditional: OSS on steps 1..m-1 + closed-form final step (Rao-Blackwell).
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

# Cody (1969) Chebyshev rational coefficients for erfc(x), highest power first.
_ERFC1_P = (1.857777061846031526730e-1, 3.161123743870565596947e0, 1.138641541510501556495e2,
            3.774852376853020208137e2, 3.209377589138469472562e3)
_ERFC1_Q = (1.0, 2.360129095234412093499e1, 2.440246379344441733056e2,
            1.282616526077372275645e3, 2.844236833439170622273e3)
_ERFC2_P = (2.15311535474403846343e-8, 5.64188496988670089180e-1, 8.88314979438837594118e0,
            6.61191906371416294775e1, 2.98635138197400131132e2, 8.81952221241769090411e2,
            1.71204761263407058314e3, 2.05107837782607146532e3, 1.23033935479799725272e3)
_ERFC2_Q = (1.0, 1.57449261107098347253e1, 1.17693950891312499305e2, 5.37181101862009857509e2,
            1.62138957456669018874e3, 3.29079923573345962678e3, 4.36261909014324715820e3,
            3.43936767414372163696e3, 1.23033935480374942043e3)
_ERFC3_P = (1.63153871373020978498e-2, 3.05326634961232344035e-1, 3.60344899949804439429e-1,
            1.25781726111229246204e-1, 1.60837851487422766278e-2, 6.58749161529837803157e-4)
_ERFC3_Q = (1.0, 2.56852019228982242072e0, 1.87295284992346047209e0,
            5.27905102951428412248e-1, 6.05183413124413191178e-2, 2.33520497626869185443e-3)
_ACKLAM_TAIL_P = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                  -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_ACKLAM_TAIL_Q = (7.784695709041462e-03, 3.224671290700398e-01,
                  2.445134137142996e+00, 3.754408661907416e+00, 1.0)
_ACKLAM_MID_P = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_ACKLAM_MID_Q = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                 6.680131188771972e+01, -1.328068155288572e+01, 1.0)


def _horner(coeffs, x):
    acc = coeffs[0] * x + coeffs[1] if coeffs[0] != 1.0 else x + coeffs[1]
    for c in coeffs[2:]:
        acc = acc * x + c
    return acc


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
        erf_val = z * _horner(_ERFC1_P, z2) / _horner(_ERFC1_Q, z2)
        out[m1] = np.where(x1[m1] >= 0.0, 1.0 - erf_val, 1.0 + erf_val)
    m2 = (~m1) & (ax <= 4.0)
    if np.any(m2):
        z = ax[m2]
        res = np.exp(-z * z) * (_horner(_ERFC2_P, z) / _horner(_ERFC2_Q, z))
        out[m2] = np.where(x1[m2] >= 0.0, res, 2.0 - res)
    m3 = ax > 4.0
    if np.any(m3):
        z = ax[m3]
        y = 1.0 / (z * z)
        res = (np.exp(-z * z) / z) * (_INV_SQRTPI - y * _horner(_ERFC3_P, y) / _horner(_ERFC3_Q, y))
        out[m3] = np.where(x1[m3] >= 0.0, res, 2.0 - res)
    return out.reshape(x.shape) if not scalar else float(out[0])


def _normal_pdf(z):
    z = np.asarray(z, dtype=float)
    return _INV_SQRT2PI * np.exp(-0.5 * z * z)


def _normal_cdf(z):
    return 0.5 * _erfc_vec(-np.asarray(z, dtype=float) / _SQRT2)


def _normal_prob_interval(lower, upper):
    """Accurate P(lower < Z < upper) for Z ~ N(0, 1) with lower <= upper."""
    lo, hi = np.broadcast_arrays(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float))
    pos = (lo + hi) >= 0.0
    out = np.empty(lo.shape, dtype=float)
    if np.any(pos):
        out[pos] = 0.5 * (_erfc_vec(lo[pos] / _SQRT2) - _erfc_vec(hi[pos] / _SQRT2))
    if np.any(~pos):
        out[~pos] = 0.5 * (_erfc_vec(-hi[~pos] / _SQRT2) - _erfc_vec(-lo[~pos] / _SQRT2))
    return out


def _inv_mills_and_log_sf(a):
    """Return (lambda(a), log Phi(-a), Phi(-a)) without overflow or underflow."""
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
    """Compute Phi^{-1}(exp(log_p)) <= 0 for log_p <= log(0.5) via Acklam's approximation."""
    log_p = np.asarray(log_p, dtype=float)
    out = np.empty_like(log_p)
    tail = log_p < _LOG_P_LOW
    if np.any(tail):
        lp = log_p[tail]
        r = np.sqrt(-2.0 * lp)
        z = _horner(_ACKLAM_TAIL_P, r) / _horner(_ACKLAM_TAIL_Q, r)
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
        z = _horner(_ACKLAM_MID_P, r) * q / _horner(_ACKLAM_MID_Q, r)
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
    upper = log_q <= _LOG_HALF
    if np.any(upper):
        z[upper] = -_normal_ppf_lower_from_log_p(log_q[upper], refine=False)
    lower = ~upper
    if np.any(lower):
        al = a[lower]
        sfl = sf_a[lower]
        phi_a = np.where(al >= -2.0, 1.0 - sfl, 0.0)
        deep = (al >= -9.0) & (al < -2.0)
        if np.any(deep):
            phi_a[deep] = 0.5 * _erfc_vec(-al[deep] / _SQRT2)
        z[lower] = _normal_ppf_lower_from_log_p(np.log(phi_a + (1.0 - u[lower]) * sfl), refine=False)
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
    """Parallel Welford accumulator for independent scalar columns."""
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
        block_m2 = np.array([float(np.dot(c - m, c - m)) for c, m in zip(cols, block_mean)], dtype=float)
        delta = block_mean - self.mean
        total = self.n + n
        self.m2 += block_m2 + delta * delta * (self.n * n / total)
        self.mean += delta * (n / total)
        self.n = total

    def standard_errors(self):
        return np.sqrt(np.maximum(self.m2 / (self.n - 1), 0.0) / self.n)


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
    phi_b, phi_k = _normal_pdf(z_b), _normal_pdf(z_k)
    value = strike * p_k - fwd * p_s
    d_x = -fwd * p_s + ((strike - barrier) / s) * phi_b
    d2_x_minus_d_x = (strike / s) * (phi_k - phi_b) + ((strike - barrier) / (s * s)) * z_b * phi_b
    d_sigma = strike * math.sqrt(dt) * (phi_k - phi_b) + ((strike - barrier) / sigma) * z_b * phi_b
    return value, d_x, d2_x_minus_d_x, d_sigma, _normal_cdf(-z_b)


def _composite_gl_grid(lower, upper, panel_width, order):
    """Composite Gauss-Legendre nodes and weights on [lower, upper]."""
    edges = np.linspace(lower, upper, max(1, int(math.ceil((upper - lower) / panel_width))) + 1)
    gl_nodes, gl_weights = _leggauss(order)
    half = 0.5 * (edges[1:] - edges[:-1])
    mid = 0.5 * (edges[1:] + edges[:-1])
    return (mid[:, None] + half[:, None] * gl_nodes[None, :]).ravel(), (half[:, None] * gl_weights[None, :]).ravel()


def _quadrature_setup(model, contract, points_per_sd, width, order):
    """Shared time-step arrays and composite Gauss-Legendre grid on [lower, upper]."""
    times = np.asarray(contract.monitoring_times, dtype=float)
    dt = np.diff(times, prepend=0.0)
    sigma, carry = model.volatility, model.rate - model.dividend
    drifts = (carry - 0.5 * sigma * sigma) * dt
    sds = sigma * np.sqrt(dt)
    x0, log_b = math.log(model.spot), math.log(contract.barrier)
    cum_mean = np.cumsum(drifts[:-1])
    prev_sd = sigma * math.sqrt(float(times[-2]))
    lower = max(log_b, x0 + min(0.0, float(cum_mean.min())) - width * prev_sd)
    upper = max(x0 + max(0.0, float(cum_mean.max())) + width * prev_sd, lower + 2.0 * prev_sd)
    nodes, weights = _composite_gl_grid(lower, upper, (order / points_per_sd) * float(sds.min()), order)
    uniform_mid = bool(np.allclose(dt[1:-1], dt[1], rtol=1e-12, atol=0.0)) if len(dt) > 2 else False
    return times, dt, drifts, sds, x0, log_b, nodes, weights, uniform_mid


def _transition_matrices(nodes, weights, mu_k, s_k, sigma, dt_k, *, need_vega=False, need_bwd=False):
    """Transition kernel K(y, x) * w(x) and optional vega derivative or backward transpose."""
    z = (nodes[:, None] - nodes[None, :] - mu_k) / s_k
    raw = _normal_pdf(z) / s_k
    fwd = raw * weights[None, :]
    extra = None
    if need_vega:
        extra = fwd * ((z * z - 1.0) / sigma - z * math.sqrt(dt_k))
    elif need_bwd:
        extra = raw.T * weights[None, :]
    return fwd, extra


def _validate_quadrature(points_per_sd, width, order):
    if not points_per_sd >= 1.0 or not width > 0.0:
        raise ValueError("Use points_per_sd >= 1 and a positive width.")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 4:
        raise ValueError("Gauss-Legendre order must be an integer of at least 4.")


def _solve_reference(model, contract, points_per_sd, width, order):
    carry, sigma = model.rate - model.dividend, model.volatility
    discount = math.exp(-model.rate * contract.maturity)
    if len(contract.monitoring_times) == 1:
        val, dx, d2x_dx, dsig, surv = _final_step_values(
            math.log(model.spot), contract.strike, contract.barrier, carry, sigma, float(contract.monitoring_times[0])
        )
        return dict(price=float(discount * val), delta=float(discount * dx / model.spot),
                    gamma=float(discount * d2x_dx / (model.spot * model.spot)),
                    vega=float(discount * dsig), survival_probability=float(surv), grid_points=0)

    _, dt, drifts, sds, x0, _, nodes, weights, uniform_mid = _quadrature_setup(
        model, contract, points_per_sd, width, order
    )
    z1 = (nodes - x0 - drifts[0]) / sds[0]
    p = _normal_pdf(z1) / sds[0]
    state = np.column_stack((
        p,
        (z1 / sds[0]) * p,
        ((z1 * z1 - 1.0) / (sds[0] * sds[0])) * p,
        ((z1 * z1 - 1.0) / sigma - z1 * math.sqrt(float(dt[0]))) * p,
    ))
    cached = (
        _transition_matrices(nodes, weights, float(drifts[1]), float(sds[1]), sigma, float(dt[1]), need_vega=True)
        if uniform_mid else None
    )
    for j in range(1, len(dt) - 1):
        kernel, kernel_sig = cached or _transition_matrices(
            nodes, weights, float(drifts[j]), float(sds[j]), sigma, float(dt[j]), need_vega=True
        )
        p_prev = state[:, 0]
        state = kernel @ state
        state[:, 3] += kernel_sig @ p_prev

    h, _, _, h_sig, surv_last = _final_step_values(
        nodes, contract.strike, contract.barrier, carry, sigma, float(dt[-1])
    )
    wh = weights * h
    return dict(
        price=discount * float(np.dot(wh, state[:, 0])),
        delta=discount * float(np.dot(wh, state[:, 1])) / model.spot,
        gamma=discount * float(np.dot(wh, state[:, 2] - state[:, 1])) / (model.spot * model.spot),
        vega=discount * (float(np.dot(weights * h_sig, state[:, 0])) + float(np.dot(wh, state[:, 3]))),
        survival_probability=float(np.dot(weights * surv_last, state[:, 0])),
        grid_points=len(nodes),
    )


def barrier_put_reference(model, contract, *, points_per_sd=4.0, width=10.0, order=16):
    """Deterministic price, delta, gamma and vega by composite Gauss-Legendre recursion."""
    _validate_model_contract(model, contract)
    _validate_quadrature(points_per_sd, width, order)
    coarse = _solve_reference(model, contract, float(points_per_sd), float(width), int(order))
    fine = _solve_reference(model, contract, 1.5 * float(points_per_sd), float(width) + 1.0, int(order))
    refinement = max(abs(fine[k] - coarse[k]) for k in ("price", "delta", "gamma", "vega"))
    return BarrierReference(refinement=refinement, **fine)


def _solve_boundary_terms(model, contract, points_per_sd, width, order):
    """Exact omitted boundary terms sum_j exp(-r t_j) p_j(b^+) v_j(b^+)."""
    carry, sigma = model.rate - model.dividend, model.volatility
    if len(contract.monitoring_times) == 1:
        t1 = float(contract.monitoring_times[0])
        x0, log_b = math.log(model.spot), math.log(contract.barrier)
        s1, mu1 = sigma * math.sqrt(t1), (carry - 0.5 * sigma * sigma) * t1
        p_b, v_b = np.array([float(_normal_pdf((log_b - x0 - mu1) / s1) / s1)]), np.array([contract.strike - contract.barrier])
        times = np.array([t1])
    else:
        times, dt, drifts, sds, x0, log_b, nodes, weights, uniform_mid = _quadrature_setup(
            model, contract, points_per_sd, width, order
        )
        m = len(dt)
        p_b, v_b = np.empty(m, dtype=float), np.empty(m, dtype=float)
        p_b[0] = float(_normal_pdf((log_b - x0 - drifts[0]) / sds[0]) / sds[0])
        p = _normal_pdf((nodes - x0 - drifts[0]) / sds[0]) / sds[0]
        fwd_k, bwd_k = (
            _transition_matrices(nodes, weights, float(drifts[1]), float(sds[1]), sigma, float(dt[1]), need_bwd=True)
            if uniform_mid else (None, None)
        )
        for j in range(1, m):
            s_j, mu_j = float(sds[j]), float(drifts[j])
            p_b[j] = float(np.dot((_normal_pdf((log_b - nodes - mu_j) / s_j) / s_j) * weights, p))
            if j < m - 1:
                p = (fwd_k if uniform_mid else _transition_matrices(nodes, weights, mu_j, s_j, sigma, float(dt[j]))[0]) @ p

        v_b[m - 1] = contract.strike - contract.barrier
        disc_last = math.exp(-model.rate * float(dt[-1]))
        v = disc_last * _final_step_values(nodes, contract.strike, contract.barrier, carry, sigma, float(dt[-1]))[0]
        v_b[m - 2] = disc_last * float(
            _final_step_values(log_b, contract.strike, contract.barrier, carry, sigma, float(dt[-1]))[0]
        )
        for j in range(m - 3, -1, -1):
            s_n, mu_n = float(sds[j + 1]), float(drifts[j + 1])
            disc_n = math.exp(-model.rate * float(dt[j + 1]))
            v_b[j] = disc_n * float(np.dot((_normal_pdf((nodes - log_b - mu_n) / s_n) / s_n) * weights, v))
            k_b = bwd_k if uniform_mid else _transition_matrices(nodes, weights, mu_n, s_n, sigma, float(dt[j + 1]), need_bwd=True)[1]
            v = disc_n * (k_b @ v)

    c_sig = (log_b - x0 - (carry + 0.5 * sigma * sigma) * times) / sigma
    terms = np.exp(-model.rate * times) * p_b * v_b
    return float(np.sum(terms) / model.spot), float(np.sum(terms * c_sig))


def naive_pathwise_bias_reference(model, contract, *, points_per_sd=4.0, width=10.0, order=16):
    """Exact omitted boundary terms (True Greek - E[Naive Pathwise]) for delta and vega."""
    ref = barrier_put_reference(model, contract, points_per_sd=points_per_sd, width=width, order=order)
    c_d, c_v = _solve_boundary_terms(model, contract, float(points_per_sd), float(width), int(order))
    f_d, f_v = _solve_boundary_terms(model, contract, 1.5 * float(points_per_sd), float(width) + 1.0, int(order))
    return NaivePathwiseBiasReference(
        true_delta=ref.delta, expected_naive_delta=ref.delta - f_d, missing_delta=f_d,
        true_vega=ref.vega, expected_naive_vega=ref.vega - f_v, missing_vega=f_v,
        refinement=max(ref.refinement, abs(f_d - c_d), abs(f_v - c_v)),
    )


def continuous_down_and_out_put(model, contract, *, bgk_shift=False):
    """Closed-form continuous down-and-out put (optionally with BGK discrete shift)."""
    _validate_model_contract(model, contract)
    barrier = contract.barrier
    if bgk_shift:
        barrier *= math.exp(-0.5825971579390107 * model.volatility * math.sqrt(
            contract.maturity / len(contract.monitoring_times)
        ))
    carry, sigma = model.rate - model.dividend, model.volatility
    lam = 2.0 * carry / (sigma * sigma) - 1.0
    v_dir = _final_step_values(math.log(model.spot), contract.strike, barrier, carry, sigma, contract.maturity)[0]
    v_ref = _final_step_values(
        math.log(barrier * barrier / model.spot), contract.strike, barrier, carry, sigma, contract.maturity
    )[0]
    return float(math.exp(-model.rate * contract.maturity) * (v_dir - ((barrier / model.spot) ** lam) * v_ref))


def _simulate_gbm_log_min_and_terminal(dt, carry, sigma, z):
    """Simulate log(S_T/S_0), min_i log(S_{t_i}/S_0), W_T and sum_i (z_i^2 - 1)."""
    root_dt = np.sqrt(dt)
    mu, s = (carry - 0.5 * sigma * sigma) * dt, sigma * root_dt
    n, m = z.shape
    log_rel = np.zeros(n, dtype=float)
    min_log_rel = np.full(n, np.inf, dtype=float)
    brownian = np.zeros(n, dtype=float)
    sum_z2_minus_1 = np.zeros(n, dtype=float)
    for i in range(m):
        zi = z[:, i]
        brownian += root_dt[i] * zi
        sum_z2_minus_1 += zi * zi - 1.0
        log_rel += mu[i] + s[i] * zi
        np.minimum(min_log_rel, log_rel, out=min_log_rel)
    return log_rel, min_log_rel, brownian, sum_z2_minus_1


def _run(
    model, contract, n_paths, seed, block_size, sampler, method,
    *, path_multiplier=1, step_multiplier=1, bump_spot=None, bump_vol=None,
):
    """Shared bounded-memory Monte Carlo driver for barrier Greek estimators."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)
    for start in range(0, n_paths, block_size):
        moments.update(*sampler(min(block_size, n_paths - start), rng))
    ses = moments.standard_errors()
    m = len(contract.monitoring_times)
    return BarrierGreekEstimate(
        method=method,
        price=float(moments.mean[0]), price_se=float(ses[0]),
        delta=float(moments.mean[1]), delta_se=float(ses[1]),
        vega=float(moments.mean[2]), vega_se=float(ses[2]),
        independent_samples=int(n_paths),
        path_evaluations=path_multiplier * int(n_paths),
        step_evaluations=step_multiplier * int(n_paths) * m,
        bump_spot=bump_spot, bump_vol=bump_vol,
    )


def estimate_naive_pathwise(model, contract, *, n_paths, seed, block_size=4096):
    """Naive pathwise price, delta and vega (biased: omits barrier-crossing terms)."""
    _validate_model_contract(model, contract)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m, carry, sigma = len(dt), model.rate - model.dividend, model.volatility
    discount = math.exp(-model.rate * contract.maturity)
    log_s0, log_b_rel = math.log(model.spot), math.log(contract.barrier / model.spot)

    def _block(n, rng):
        z = rng.standard_normal((n, m))
        log_rel, min_log_rel, w_t, _ = _simulate_gbm_log_min_and_terminal(dt, carry, sigma, z)
        s_t = np.exp(log_s0 + log_rel)
        itm_alive = (min_log_rel > log_b_rel) & (s_t < contract.strike)
        return (
            np.where(itm_alive, discount * (contract.strike - s_t), 0.0),
            np.where(itm_alive, -discount * (s_t / model.spot), 0.0),
            np.where(itm_alive, -discount * s_t * (w_t - sigma * contract.maturity), 0.0),
        )

    return _run(model, contract, n_paths, seed, block_size, _block, "naive_pathwise")


def estimate_likelihood_ratio(model, contract, *, n_paths, seed, block_size=4096):
    """Unbiased likelihood-ratio (score function) estimator for price, delta and vega."""
    _validate_model_contract(model, contract)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m, carry, sigma = len(dt), model.rate - model.dividend, model.volatility
    discount = math.exp(-model.rate * contract.maturity)
    log_s0, log_b_rel = math.log(model.spot), math.log(contract.barrier / model.spot)
    inv_s0_s1, inv_sigma = 1.0 / (model.spot * sigma * math.sqrt(float(dt[0]))), 1.0 / sigma

    def _block(n, rng):
        z = rng.standard_normal((n, m))
        log_rel, min_log_rel, w_t, sum_z2_m1 = _simulate_gbm_log_min_and_terminal(dt, carry, sigma, z)
        s_t = np.exp(log_s0 + log_rel)
        payoff = np.where((min_log_rel > log_b_rel) & (s_t < contract.strike), discount * (contract.strike - s_t), 0.0)
        return payoff, payoff * (z[:, 0] * inv_s0_s1), payoff * (sum_z2_m1 * inv_sigma - w_t)

    return _run(model, contract, n_paths, seed, block_size, _block, "likelihood_ratio")


def _fd_payoff_at_spot(spot, strike, barrier, discount, log_rel, min_log_rel):
    s_t = spot * np.exp(log_rel)
    return np.where((min_log_rel > math.log(barrier / spot)) & (s_t < strike), discount * (strike - s_t), 0.0)


def _fd_payoff_at_vol(model, contract, sigma, dt, z):
    log_rel, min_log_rel, _, _ = _simulate_gbm_log_min_and_terminal(dt, model.rate - model.dividend, sigma, z)
    return _fd_payoff_at_spot(
        model.spot, contract.strike, contract.barrier, math.exp(-model.rate * contract.maturity), log_rel, min_log_rel
    )


def _fd_ladder(values, cap, *, append_cap=False):
    cands = tuple(sorted(set(v for v in values if 0.0 < v <= cap)))
    if len(cands) < 3:
        return tuple(cap * f for f in (0.05, 0.125, 0.25, 0.5, 0.75, 1.0))
    return cands + (cap,) if append_cap and cands[-1] < 0.75 * cap else cands


def tune_central_fd(
    model, contract, *, target_paths, pilot_paths=8192, seed=0,
    spot_rel_grid=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3.5e-2, 5e-2, 8e-2),
    vol_grid=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 7e-2), block_size=4096,
):
    """Select central-FD spot and vol bump sizes on an independent pilot stream."""
    _validate_model_contract(model, contract)
    _validate_count(target_paths, "Target paths")
    _validate_count(pilot_paths, "Pilot paths")
    _validate_count(block_size, "Block size", 1)

    spot_candidates = _fd_ladder([model.spot * r for r in spot_rel_grid], 0.8 * (model.spot - contract.barrier), append_cap=True)
    vol_candidates = _fd_ladder(vol_grid, 0.4 * model.volatility)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m, carry, discount = len(dt), model.rate - model.dividend, math.exp(-model.rate * contract.maturity)
    rng = np.random.default_rng(seed)
    idx_s_hi, idx_s_lo = len(spot_candidates) - 1, max(0, len(spot_candidates) - 2)
    idx_v_hi, idx_v_lo = len(vol_candidates) - 1, max(0, len(vol_candidates) - 2)
    spot_moments, vol_moments = _VectorMoments(len(spot_candidates) + 1), _VectorMoments(len(vol_candidates) + 1)

    for start in range(0, pilot_paths, block_size):
        z = rng.standard_normal((min(block_size, pilot_paths - start), m))
        log_rel, min_log_rel, _, _ = _simulate_gbm_log_min_and_terminal(dt, carry, model.volatility, z)
        spot_cols = [
            (_fd_payoff_at_spot(model.spot + h, contract.strike, contract.barrier, discount, log_rel, min_log_rel)
             - _fd_payoff_at_spot(model.spot - h, contract.strike, contract.barrier, discount, log_rel, min_log_rel)) / (2.0 * h)
            for h in spot_candidates
        ]
        spot_moments.update(*spot_cols, spot_cols[idx_s_hi] - spot_cols[idx_s_lo])
        vol_cols = [
            (_fd_payoff_at_vol(model, contract, model.volatility + h, dt, z)
             - _fd_payoff_at_vol(model, contract, model.volatility - h, dt, z)) / (2.0 * h)
            for h in vol_candidates
        ]
        vol_moments.update(*vol_cols, vol_cols[idx_v_hi] - vol_cols[idx_v_lo])

    def _pick(candidates, moments, hi, lo):
        hs = np.asarray(candidates, dtype=float)
        variances = np.maximum(moments.m2[:-1] / (moments.n - 1), 0.0)
        denom = hs[hi] ** 2 - hs[lo] ** 2
        c_b = moments.mean[-1] / denom
        var_cb = max(moments.m2[-1] / (moments.n - 1), 0.0) / (moments.n * denom * denom)
        c_b_sq = max(0.25 * var_cb, c_b * c_b - var_cb)
        c_v = float(np.median(hs[len(hs) // 2:] * variances[len(hs) // 2:]))
        pred_mse = c_b_sq * (hs ** 4) + np.maximum(variances, 0.5 * c_v / hs) / target_paths
        return float(hs[int(np.argmin(pred_mse))]), tuple(float(math.sqrt(x)) for x in pred_mse)

    best_spot, spot_rmse = _pick(spot_candidates, spot_moments, idx_s_hi, idx_s_lo)
    best_vol, vol_rmse = _pick(vol_candidates, vol_moments, idx_v_hi, idx_v_lo)
    return FDBumpPilot(best_spot, best_vol, int(pilot_paths), int(target_paths), seed,
                       spot_candidates, vol_candidates, spot_rmse, vol_rmse)


def estimate_central_fd(model, contract, *, n_paths, seed, bump_spot, bump_vol, block_size=4096):
    """Central finite differences with common random numbers for price, delta and vega."""
    _validate_model_contract(model, contract)
    if not (math.isfinite(bump_spot) and 0.0 < bump_spot < model.spot - contract.barrier):
        raise ValueError("bump_spot must satisfy 0 < bump_spot < spot - barrier.")
    if not (math.isfinite(bump_vol) and 0.0 < bump_vol < model.volatility):
        raise ValueError("bump_vol must satisfy 0 < bump_vol < volatility.")
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    m, carry = len(dt), model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)

    def _block(n, rng):
        z = rng.standard_normal((n, m))
        log_rel, min_log_rel, _, _ = _simulate_gbm_log_min_and_terminal(dt, carry, model.volatility, z)
        y0 = _fd_payoff_at_spot(model.spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel)
        delta = (
            _fd_payoff_at_spot(model.spot + bump_spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel)
            - _fd_payoff_at_spot(model.spot - bump_spot, contract.strike, contract.barrier, discount, log_rel, min_log_rel)
        ) / (2.0 * bump_spot)
        vega = (
            _fd_payoff_at_vol(model, contract, model.volatility + bump_vol, dt, z)
            - _fd_payoff_at_vol(model, contract, model.volatility - bump_vol, dt, z)
        ) / (2.0 * bump_vol)
        return y0, delta, vega

    return _run(
        model, contract, n_paths, seed, block_size, _block, "central_fd",
        path_multiplier=5, step_multiplier=3, bump_spot=float(bump_spot), bump_vol=float(bump_vol),
    )


def _oss_propagate(model, contract, dt, n, rng):
    """Propagate Glasserman-Staum one-step survival state and (S_0, sigma) sensitivities."""
    sigma, inv_sigma = model.volatility, 1.0 / model.volatility
    carry, log_b = model.rate - model.dividend, math.log(contract.barrier)
    root_dt = np.sqrt(dt)
    mu, s = (carry - 0.5 * sigma * sigma) * dt, sigma * root_dt
    eps = 2.0 ** -53

    x = np.full(n, math.log(model.spot), dtype=float)
    dx_s = np.full(n, 1.0 / model.spot, dtype=float)
    dx_v = np.zeros(n, dtype=float)
    log_w = np.zeros(n, dtype=float)
    dlogw_s = np.zeros(n, dtype=float)
    dlogw_v = np.zeros(n, dtype=float)

    for i in range(len(dt)):
        si, mui, rdi = float(s[i]), float(mu[i]), float(root_dt[i])
        inv_si = 1.0 / si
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
        ratio = np.where(lam_a > 0.0, np.exp(np.minimum(log_ui + 0.5 * (z - a) * (z + a), 0.0)), 0.0)
        one_minus_ratio = 1.0 - ratio
        x = x + mui + si * z
        dx_s = one_minus_ratio * dx_s
        dx_v = one_minus_ratio * dx_v + rdi * ((z - si) + ratio * (si - a))
    return x, dx_s, dx_v, np.exp(log_w), dlogw_s, dlogw_v


def estimate_one_step_survival(model, contract, *, n_paths, seed, block_size=4096):
    """Glasserman-Staum (2001) one-step survival with exact pathwise delta and vega."""
    _validate_model_contract(model, contract)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    discount = math.exp(-model.rate * contract.maturity)

    def _block(n, rng):
        x, dx_s, dx_v, w, dlogw_s, dlogw_v = _oss_propagate(model, contract, dt, n, rng)
        s_t = np.exp(x)
        itm = s_t < contract.strike
        intrinsic = np.where(itm, contract.strike - s_t, 0.0)
        dw = discount * w
        return (
            dw * intrinsic,
            dw * (intrinsic * dlogw_s - np.where(itm, s_t * dx_s, 0.0)),
            dw * (intrinsic * dlogw_v - np.where(itm, s_t * dx_v, 0.0)),
        )

    return _run(model, contract, n_paths, seed, block_size, _block, "one_step_survival")


def estimate_oss_conditional(model, contract, *, n_paths, seed, block_size=4096):
    """One-step survival on steps 1..m-1 with exact closed-form final step (Rao-Blackwell)."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    carry = model.rate - model.dividend
    discount = math.exp(-model.rate * contract.maturity)
    if len(dt) == 1:
        val, dx, _, dsig, _ = _final_step_values(
            math.log(model.spot), contract.strike, contract.barrier, carry, model.volatility, float(dt[0])
        )
        return BarrierGreekEstimate(
            "oss_conditional", float(discount * val), 0.0, float(discount * dx / model.spot), 0.0,
            float(discount * dsig), 0.0, int(n_paths), int(n_paths), int(n_paths),
        )
    dt_last = float(dt[-1])

    def _block(n, rng):
        x, dx_s, dx_v, w, dlogw_s, dlogw_v = _oss_propagate(model, contract, dt[:-1], n, rng)
        h, h_x, _, h_sig, _ = _final_step_values(x, contract.strike, contract.barrier, carry, model.volatility, dt_last)
        dw = discount * w
        return dw * h, dw * (h * dlogw_s + h_x * dx_s), dw * (h * dlogw_v + h_x * dx_v + h_sig)

    return _run(model, contract, n_paths, seed, block_size, _block, "oss_conditional")
