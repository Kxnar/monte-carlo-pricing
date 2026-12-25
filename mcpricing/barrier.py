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
from dataclasses import dataclass, replace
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


def _steps(model, contract):
    """Length of each monitoring step, and mean and standard deviation of log S over it."""
    dt = np.diff(contract.monitoring_times, prepend=0.0)
    sigma, carry = model.volatility, model.rate - model.dividend
    return dt, (carry - 0.5 * sigma * sigma) * dt, sigma * np.sqrt(dt)


def _discount(model, contract):
    return math.exp(-model.rate * contract.maturity)


# --- Deterministic values ----------------------------------------------------------------

def _final_step_values(model, contract, x):
    """h(x) = E[(K - S_T)^+ 1_{S_T > B} | log S at the last date before T is x], undiscounted.

    Returns h, h_x, h_xx - h_x, h_sigma and the survival probability of the last step.
    """
    strike, barrier = contract.strike, contract.barrier
    dt, mu, s = (float(a[-1]) for a in _steps(model, contract))
    x = np.asarray(x, dtype=float)
    z_b = (math.log(barrier) - x - mu) / s
    z_k = (math.log(strike) - x - mu) / s
    p_k = _normal_prob_interval(z_b, z_k)
    p_s = _normal_prob_interval(z_b - s, z_k - s)
    fwd = np.exp(x + (model.rate - model.dividend) * dt)
    phi_b, phi_k = _normal_pdf(z_b), _normal_pdf(z_k)
    jump = strike - barrier  # size of the payoff jump at the barrier
    value = strike * p_k - fwd * p_s
    # The phi(z_k) terms of h_x cancel; the barrier leaves jump * phi(z_b) / s.
    d_x = -fwd * p_s + (jump / s) * phi_b
    d2_x_minus_d_x = (strike / s) * (phi_k - phi_b) + (jump / (s * s)) * z_b * phi_b
    d_sigma = strike * math.sqrt(dt) * (phi_k - phi_b) + (jump / model.volatility) * z_b * phi_b
    return value, d_x, d2_x_minus_d_x, d_sigma, _normal_cdf(-z_b)


class _Quadrature:
    """Gauss-Legendre panels for log S on [log B, upper], and the density of each step."""
    def __init__(self, model, contract, points_per_sd, width, order):
        self.x0, self.log_b = math.log(model.spot), math.log(contract.barrier)
        self.dt, self.mu, self.s = _steps(model, contract)
        if len(self.dt) == 1:
            return  # one date: the final step from x0 is closed form and needs no grid
        mean = np.cumsum(self.mu[:-1])
        sd = model.volatility * math.sqrt(contract.monitoring_times[-2])
        lower = max(self.log_b, self.x0 + min(0.0, float(mean.min())) - width * sd)
        upper = max(self.x0 + max(0.0, float(mean.max())) + width * sd, lower + 2.0 * sd)
        panel_width = (order / points_per_sd) * float(self.s.min())
        edges = np.linspace(lower, upper, max(1, int(math.ceil((upper - lower) / panel_width))) + 1)
        half, mid = 0.5 * (edges[1:] - edges[:-1]), 0.5 * (edges[1:] + edges[:-1])
        nodes, weights = _leggauss(order)
        self.nodes = (mid[:, None] + half[:, None] * nodes).ravel()
        self.weights = (half[:, None] * weights).ravel()
        # Steps 1, ..., m - 2 run from grid to grid; if they are equal one matrix serves them all.
        self.equal_steps = len(self.dt) > 2 and np.allclose(self.dt[1:-1], self.dt[1], rtol=1e-12, atol=0.0)

    def density(self, y, x, j):
        """Density at y of log S after step j (counted from 0) started at x."""
        return _normal_pdf((y - x - self.mu[j]) / self.s[j]) / self.s[j]


def _solve_reference(model, contract, points_per_sd, width, order):
    discount, spot, sigma = _discount(model, contract), model.spot, model.volatility
    q = _Quadrature(model, contract, points_per_sd, width, order)
    if len(q.dt) == 1:
        h, h_x, h_xx, h_sig, survival = _final_step_values(model, contract, q.x0)
        return dict(price=float(discount * h), delta=float(discount * h_x / spot),
                    gamma=float(discount * h_xx / (spot * spot)), vega=float(discount * h_sig),
                    survival_probability=float(survival), grid_points=0)

    # Columns: surviving density p of log S, and its derivatives in x0, twice in x0, in sigma.
    s, z = q.s[0], (q.nodes - q.x0 - q.mu[0]) / q.s[0]
    p = q.density(q.nodes, q.x0, 0)
    state = np.column_stack((p, (z / s) * p, ((z * z - 1.0) / (s * s)) * p,
                             ((z * z - 1.0) / sigma - z * math.sqrt(q.dt[0])) * p))
    for j in range(1, len(q.dt) - 1):
        if j == 1 or not q.equal_steps:
            z = (q.nodes[:, None] - q.nodes - q.mu[j]) / q.s[j]
            kernel = (_normal_pdf(z) / q.s[j]) * q.weights
            kernel_sig = kernel * ((z * z - 1.0) / sigma - z * math.sqrt(q.dt[j]))
        p = state[:, 0]
        state = kernel @ state
        state[:, 3] += kernel_sig @ p

    h, _, _, h_sig, survival = _final_step_values(model, contract, q.nodes)
    p, p_x, p_xx, p_sig = state.T
    integral = lambda f, g: float(np.dot(q.weights * f, g))
    return dict(price=discount * integral(h, p), delta=discount * integral(h, p_x) / spot,
                gamma=discount * integral(h, p_xx - p_x) / (spot * spot),
                vega=discount * (integral(h_sig, p) + integral(h, p_sig)),
                survival_probability=integral(survival, p), grid_points=len(q.nodes))


def _solve_boundary_terms(model, contract, points_per_sd, width, order):
    """The terms sum_j exp(-r t_j) p_j(b) v_j(b) d log S_{t_j}/d theta that naive pathwise omits."""
    q = _Quadrature(model, contract, points_per_sd, width, order)
    m, times = len(q.dt), np.asarray(contract.monitoring_times)
    step_discount = np.exp(-model.rate * q.dt)
    p_b, v_b = np.empty(m), np.empty(m)

    # Forward: surviving density at the barrier just after each date.
    p_b[0] = q.density(q.log_b, q.x0, 0)
    if m > 1:
        p = q.density(q.nodes, q.x0, 0)
    for j in range(1, m):
        p_b[j] = np.dot(q.density(q.log_b, q.nodes, j) * q.weights, p)
        if j < m - 1:
            if j == 1 or not q.equal_steps:
                kernel = q.density(q.nodes[:, None], q.nodes, j) * q.weights
            p = kernel @ p

    # Backward: value v_j(b) of the contract that has survived date j with S = B.
    v_b[m - 1] = contract.strike - contract.barrier
    if m > 1:
        v = step_discount[-1] * _final_step_values(model, contract, q.nodes)[0]
        v_b[m - 2] = step_discount[-1] * _final_step_values(model, contract, q.log_b)[0]
    for j in range(m - 2, 0, -1):
        v_b[j - 1] = step_discount[j] * np.dot(q.density(q.nodes, q.log_b, j) * q.weights, v)
        if j == m - 2 or not q.equal_steps:
            kernel = q.density(q.nodes[:, None], q.nodes, 1 if q.equal_steps else j).T * q.weights
        v = step_discount[j] * (kernel @ v)

    terms = np.exp(-model.rate * times) * p_b * v_b
    # d log S_t / d sigma = W_t - sigma t, which is fixed once S_t = B.
    carry, sigma = model.rate - model.dividend, model.volatility
    d_sigma = (q.log_b - q.x0 - (carry + 0.5 * sigma * sigma) * times) / sigma
    return float(np.sum(terms) / model.spot), float(np.sum(terms * d_sigma))


def _coarse_and_fine(solve, model, contract, points_per_sd, width, order):
    """Solve on the requested grid, then with 1.5 times the points and one more standard deviation."""
    if not points_per_sd >= 1.0 or not width > 0.0:
        raise ValueError("Use points_per_sd >= 1 and a positive width.")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order < 4:
        raise ValueError("Gauss-Legendre order must be an integer of at least 4.")
    return (solve(model, contract, float(points_per_sd), float(width), int(order)),
            solve(model, contract, 1.5 * float(points_per_sd), float(width) + 1.0, int(order)))


def barrier_put_reference(model, contract, *, points_per_sd=4.0, width=10.0, order=16):
    """Deterministic price, delta, gamma and vega by composite Gauss-Legendre recursion."""
    _validate_model_contract(model, contract)
    coarse, fine = _coarse_and_fine(_solve_reference, model, contract, points_per_sd, width, order)
    refinement = max(abs(fine[k] - coarse[k]) for k in ("price", "delta", "gamma", "vega"))
    return BarrierReference(refinement=refinement, **fine)


def naive_pathwise_bias_reference(model, contract, *, points_per_sd=4.0, width=10.0, order=16):
    """Exact omitted boundary terms (True Greek - E[Naive Pathwise]) for delta and vega."""
    ref = barrier_put_reference(model, contract, points_per_sd=points_per_sd, width=width, order=order)
    coarse, (delta, vega) = _coarse_and_fine(
        _solve_boundary_terms, model, contract, points_per_sd, width, order)
    return NaivePathwiseBiasReference(
        true_delta=ref.delta, expected_naive_delta=ref.delta - delta, missing_delta=delta,
        true_vega=ref.vega, expected_naive_vega=ref.vega - vega, missing_vega=vega,
        refinement=max(ref.refinement, abs(delta - coarse[0]), abs(vega - coarse[1])),
    )


def continuous_down_and_out_put(model, contract, *, bgk_shift=False):
    """Closed-form continuous down-and-out put by reflection.

    bgk_shift lowers the barrier by exp(-beta sigma sqrt(T/m)), beta = -zeta(1/2)/sqrt(2 pi), so
    that the value approximates monitoring at m dates (Broadie, Glasserman and Kou, 1997).
    """
    _validate_model_contract(model, contract)
    barrier, sigma, maturity = contract.barrier, model.volatility, contract.maturity
    if bgk_shift:
        dt = maturity / len(contract.monitoring_times)
        barrier *= math.exp(-0.5825971579390107 * sigma * math.sqrt(dt))
    one_step = DownAndOutPut(contract.strike, barrier, (maturity,), maturity)
    direct = _final_step_values(model, one_step, math.log(model.spot))[0]
    reflected = _final_step_values(model, one_step, math.log(barrier * barrier / model.spot))[0]
    power = 2.0 * (model.rate - model.dividend) / (sigma * sigma) - 1.0
    return float(_discount(model, contract) * (direct - ((barrier / model.spot) ** power) * reflected))


# --- Monte Carlo estimators --------------------------------------------------------------

def _estimate(method, contract, n_paths, mean, se, *, paths=1, trajectories=1, **bumps):
    """Result for n_paths observations, each using `paths` payoffs on `trajectories` simulated paths."""
    (price, delta, vega), (price_se, delta_se, vega_se) = (map(float, a) for a in (mean, se))
    n = int(n_paths)
    return BarrierGreekEstimate(method, price, price_se, delta, delta_se, vega, vega_se, n,
                                paths * n, trajectories * n * len(contract.monitoring_times), **bumps)


def _run(model, contract, n_paths, seed, block_size, sampler, method, **cost_and_bumps):
    """Average sampler(n, rng) = (payoff, delta, vega) over blocks of at most block_size paths."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)
    for start in range(0, n_paths, block_size):
        moments.update(*sampler(min(block_size, n_paths - start), rng))
    return _estimate(method, contract, n_paths, moments.mean, moments.standard_errors(), **cost_and_bumps)


def _simulate(model, contract, z):
    """log(S_T/S_0), min_i log(S_{t_i}/S_0), W_T and sum_i (z_i^2 - 1) from normals z (paths, dates)."""
    dt, mu, s = _steps(model, contract)
    root_dt = np.sqrt(dt)
    log_rel, brownian, sum_z2_minus_1 = np.zeros((3, len(z)))
    min_log_rel = np.full(len(z), np.inf)
    for i in range(len(dt)):
        zi = z[:, i]
        brownian += root_dt[i] * zi
        sum_z2_minus_1 += zi * zi - 1.0
        log_rel += mu[i] + s[i] * zi
        np.minimum(min_log_rel, log_rel, out=min_log_rel)
    return log_rel, min_log_rel, brownian, sum_z2_minus_1


def _terminal_and_paid(model, contract, log_rel, min_log_rel):
    """S_T, and whether the path survived every date and ends in the money."""
    s_t = np.exp(math.log(model.spot) + log_rel)
    return s_t, (min_log_rel > math.log(contract.barrier / model.spot)) & (s_t < contract.strike)


def estimate_naive_pathwise(model, contract, *, n_paths, seed, block_size=4096):
    """Naive pathwise price, delta and vega (biased: omits barrier-crossing terms)."""
    def sampler(n, rng):
        discount = _discount(model, contract)
        z = rng.standard_normal((n, len(contract.monitoring_times)))
        log_rel, min_log_rel, w_t, _ = _simulate(model, contract, z)
        s_t, paid = _terminal_and_paid(model, contract, log_rel, min_log_rel)
        return (np.where(paid, discount * (contract.strike - s_t), 0.0),
                np.where(paid, -discount * (s_t / model.spot), 0.0),
                np.where(paid, -discount * s_t * (w_t - model.volatility * contract.maturity), 0.0))

    return _run(model, contract, n_paths, seed, block_size, sampler, "naive_pathwise")


def estimate_likelihood_ratio(model, contract, *, n_paths, seed, block_size=4096):
    """Unbiased likelihood-ratio (score function) estimator for price, delta and vega."""
    def sampler(n, rng):
        sd_1 = float(_steps(model, contract)[2][0])
        z = rng.standard_normal((n, len(contract.monitoring_times)))
        log_rel, min_log_rel, w_t, sum_z2_minus_1 = _simulate(model, contract, z)
        s_t, paid = _terminal_and_paid(model, contract, log_rel, min_log_rel)
        payoff = np.where(paid, _discount(model, contract) * (contract.strike - s_t), 0.0)
        return (payoff, payoff * (z[:, 0] * (1.0 / (model.spot * sd_1))),
                payoff * (sum_z2_minus_1 * (1.0 / model.volatility) - w_t))

    return _run(model, contract, n_paths, seed, block_size, sampler, "likelihood_ratio")


def _central_differences(model, contract, z, spot_bumps, vol_bumps):
    """Payoffs, and lists of central differences in spot and volatility, all on the same normals z."""
    def payoff(spot, log_rel, min_log_rel):
        s_t = spot * np.exp(log_rel)
        paid = (min_log_rel > math.log(contract.barrier / spot)) & (s_t < contract.strike)
        return np.where(paid, _discount(model, contract) * (contract.strike - s_t), 0.0)

    def at_vol(sigma):
        return payoff(model.spot, *_simulate(replace(model, volatility=sigma), contract, z)[:2])

    path = _simulate(model, contract, z)[:2]  # a spot bump only rescales this path
    spot, vol = model.spot, model.volatility
    return (payoff(spot, *path),
            [(payoff(spot + h, *path) - payoff(spot - h, *path)) / (2.0 * h) for h in spot_bumps],
            [(at_vol(vol + h) - at_vol(vol - h)) / (2.0 * h) for h in vol_bumps])


def _bump_ladder(values, cap, *, append_cap=False):
    """The candidate bumps up to cap, or fixed fractions of cap when fewer than three fit."""
    ladder = tuple(sorted({v for v in values if v <= cap}))
    if len(ladder) < 3:
        return tuple(cap * f for f in (0.05, 0.125, 0.25, 0.5, 0.75, 1.0))
    return ladder + (cap,) if append_cap and ladder[-1] < 0.75 * cap else ladder


def _pick_bump(ladder, moments, target_paths):
    """Bump with the smallest predicted MSE C_B^2 h^4 + Var(h) / n, and all predicted RMSEs.

    The last column of moments is the paired difference between the two largest bumps. Under a
    bias C_B h^2 it estimates C_B; its sampling variance is subtracted from C_B^2, down to a floor,
    so that noise is not read as curvature. Tiny bumps may see no barrier crossing at all, so the
    variance is held above half of the C_V / h fitted on the larger half of the ladder.
    """
    h = np.asarray(ladder, dtype=float)
    variances = np.maximum(moments.m2 / (moments.n - 1), 0.0)
    gap = h[-1] ** 2 - h[-2] ** 2
    c_b, var_c_b = moments.mean[-1] / gap, variances[-1] / (moments.n * gap * gap)
    c_b_squared = max(0.25 * var_c_b, c_b * c_b - var_c_b)
    half = len(h) // 2
    c_v = float(np.median(h[half:] * variances[half:-1]))
    mse = c_b_squared * (h ** 4) + np.maximum(variances[:-1], 0.5 * c_v / h) / target_paths
    return float(h[int(np.argmin(mse))]), tuple(float(math.sqrt(x)) for x in mse)


def tune_central_fd(
    model, contract, *, target_paths, pilot_paths=8192, seed=0,
    spot_rel_grid=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 3.5e-2, 5e-2, 8e-2),
    vol_grid=(1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 4e-2, 7e-2), block_size=4096,
):
    """Select central-FD spot and vol bump sizes on an independent pilot stream.

    Never reads the deterministic reference.
    """
    _validate_model_contract(model, contract)
    _validate_count(target_paths, "Target paths")
    _validate_count(pilot_paths, "Pilot paths")
    _validate_count(block_size, "Block size", 1)
    spot_ladder = _bump_ladder([model.spot * r for r in spot_rel_grid],
                               0.8 * (model.spot - contract.barrier), append_cap=True)
    vol_ladder = _bump_ladder([h for h in vol_grid if h > 0.0], 0.4 * model.volatility)
    rng = np.random.default_rng(seed)
    spot_moments, vol_moments = _VectorMoments(len(spot_ladder) + 1), _VectorMoments(len(vol_ladder) + 1)
    for start in range(0, pilot_paths, block_size):
        z = rng.standard_normal((min(block_size, pilot_paths - start), len(contract.monitoring_times)))
        _, by_spot, by_vol = _central_differences(model, contract, z, spot_ladder, vol_ladder)
        spot_moments.update(*by_spot, by_spot[-1] - by_spot[-2])
        vol_moments.update(*by_vol, by_vol[-1] - by_vol[-2])
    bump_spot, spot_rmse = _pick_bump(spot_ladder, spot_moments, target_paths)
    bump_vol, vol_rmse = _pick_bump(vol_ladder, vol_moments, target_paths)
    return FDBumpPilot(bump_spot, bump_vol, int(pilot_paths), int(target_paths), seed,
                       spot_ladder, vol_ladder, spot_rmse, vol_rmse)


def estimate_central_fd(model, contract, *, n_paths, seed, bump_spot, bump_vol, block_size=4096):
    """Central finite differences with common random numbers for price, delta and vega.

    One observation takes 5 payoffs on 3 simulated paths.
    """
    _validate_model_contract(model, contract)
    if not (math.isfinite(bump_spot) and 0.0 < bump_spot < model.spot - contract.barrier):
        raise ValueError("bump_spot must satisfy 0 < bump_spot < spot - barrier.")
    if not (math.isfinite(bump_vol) and 0.0 < bump_vol < model.volatility):
        raise ValueError("bump_vol must satisfy 0 < bump_vol < volatility.")

    def sampler(n, rng):
        z = rng.standard_normal((n, len(contract.monitoring_times)))
        payoff, (delta,), (vega,) = _central_differences(model, contract, z, (bump_spot,), (bump_vol,))
        return payoff, delta, vega

    return _run(model, contract, n_paths, seed, block_size, sampler, "central_fd", paths=5, trajectories=3,
                bump_spot=float(bump_spot), bump_vol=float(bump_vol))


def _oss_propagate(model, contract, steps, n, rng):
    """Move n paths through the first `steps` dates, each step conditional on surviving it.

    Returns X = log S, its derivatives in S_0 and sigma, the survival weight W, and the
    derivatives of log W. Uniforms are drawn step by step, so memory stays O(n).
    """
    dt, mu, s = _steps(model, contract)
    log_b, inv_sigma, eps = math.log(contract.barrier), 1.0 / model.volatility, 2.0 ** -53
    x, dx_s = np.full(n, math.log(model.spot)), np.full(n, 1.0 / model.spot)
    dx_v, log_w, dlogw_s, dlogw_v = np.zeros((4, n))
    for i in range(steps):
        si, mui, inv_si = float(s[i]), float(mu[i]), 1.0 / float(s[i])
        a = (log_b - x - mui) * inv_si  # the path survives the step if Z > a
        da_s = -dx_s * inv_si
        da_v = -dx_v * inv_si + (si - a) * inv_sigma
        lam_a, log_sf_a, sf_a = _inv_mills_and_log_sf(a)
        log_w += log_sf_a
        dlogw_s -= lam_a * da_s
        dlogw_v -= lam_a * da_v
        u = np.clip(rng.random(n), eps, 1.0 - eps)
        log_u = np.log(u)
        z = _sample_lower_truncated_normal(a, u, log_u, log_sf_a, sf_a)
        # dZ/da = lambda(a) / lambda(Z) = u phi(a) / phi(Z), because Phi(-Z) = u Phi(-a).
        ratio = np.where(lam_a > 0.0, np.exp(np.minimum(log_u + 0.5 * (z - a) * (z + a), 0.0)), 0.0)
        x = x + mui + si * z
        dx_s = (1.0 - ratio) * dx_s
        dx_v = (1.0 - ratio) * dx_v + math.sqrt(dt[i]) * ((z - si) + ratio * (si - a))
    return x, dx_s, dx_v, np.exp(log_w), dlogw_s, dlogw_v


def estimate_one_step_survival(model, contract, *, n_paths, seed, block_size=4096):
    """Glasserman-Staum (2001) one-step survival with exact pathwise delta and vega."""
    def sampler(n, rng):
        x, dx_s, dx_v, w, dlogw_s, dlogw_v = _oss_propagate(
            model, contract, len(contract.monitoring_times), n, rng)
        s_t = np.exp(x)
        paid = s_t < contract.strike
        intrinsic = np.where(paid, contract.strike - s_t, 0.0)
        dw = _discount(model, contract) * w
        return (dw * intrinsic, dw * (intrinsic * dlogw_s - np.where(paid, s_t * dx_s, 0.0)),
                dw * (intrinsic * dlogw_v - np.where(paid, s_t * dx_v, 0.0)))

    return _run(model, contract, n_paths, seed, block_size, sampler, "one_step_survival")


def estimate_oss_conditional(model, contract, *, n_paths, seed, block_size=4096):
    """One-step survival on steps 1..m-1 with exact closed-form final step (Rao-Blackwell)."""
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    discount, steps = _discount(model, contract), len(contract.monitoring_times) - 1
    if steps == 0:  # nothing is left to simulate
        h, h_x, _, h_sig, _ = _final_step_values(model, contract, math.log(model.spot))
        mean = (discount * h, discount * h_x / model.spot, discount * h_sig)
        return _estimate("oss_conditional", contract, n_paths, mean, (0.0, 0.0, 0.0))

    def sampler(n, rng):
        x, dx_s, dx_v, w, dlogw_s, dlogw_v = _oss_propagate(model, contract, steps, n, rng)
        h, h_x, _, h_sig, _ = _final_step_values(model, contract, x)
        dw = discount * w
        return dw * h, dw * (h * dlogw_s + h_x * dx_s), dw * (h * dlogw_v + h_x * dx_v + h_sig)

    return _run(model, contract, n_paths, seed, block_size, sampler, "oss_conditional")
