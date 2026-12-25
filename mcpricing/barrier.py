"""Discretely monitored down-and-out European put under GBM: contract and reference.

Under risk-neutral geometric Brownian motion, X_t = log S_t evolves across
monitoring dates 0 = t_0 < t_1 < ... < t_m = T with independent Gaussian
increments X_{t_i} - X_{t_{i-1}} ~ N(mu_i, s_i^2), where
mu_i = (r - q - sigma^2 / 2) dt_i and s_i = sigma sqrt(dt_i).

The contract pays (K - S_T)^+ if S_{t_i} > B for all i = 1, ..., m, with
0 < B < min(S_0, K).

Deterministic reference
-----------------------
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
converges rapidly.

Greeks (delta, gamma, vega) are obtained by differentiating under the integral.
For m >= 2, S_0 enters only p_1(x), so d/d(log S_0) and d^2/d(log S_0)^2 pass
linearly through the transition operator; d/dsigma obeys the product rule at
each transition and on h(x). The reported ``refinement`` is the largest change
in price, delta, gamma or vega between the coarse and refined grids; it is a
deterministic numerical diagnostic, not a standard error.
"""
from dataclasses import dataclass
import math
import numpy as np

from .gbm import GBM, validate_times
from .quadrature import rule as _leggauss


_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_erfc = np.frompyfunc(math.erfc, 1, 1)


def _normal_pdf(z):
    z = np.asarray(z, dtype=float)
    return _INV_SQRT2PI * np.exp(-0.5 * z * z)


def _normal_cdf(z):
    z = np.asarray(z, dtype=float)
    return np.asarray(0.5 * _erfc(-z / _SQRT2), dtype=float)


def _normal_prob_interval(lower, upper):
    """Accurate P(lower < Z < upper) for Z ~ N(0, 1) with lower <= upper."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    lo_b, hi_b = np.broadcast_arrays(lower, upper)
    pos = (lo_b + hi_b) >= 0.0
    out = np.empty(lo_b.shape, dtype=float)
    if np.any(pos):
        out[pos] = 0.5 * (
            np.asarray(_erfc(lo_b[pos] / _SQRT2), dtype=float)
            - np.asarray(_erfc(hi_b[pos] / _SQRT2), dtype=float)
        )
    if np.any(~pos):
        out[~pos] = 0.5 * (
            np.asarray(_erfc(-hi_b[~pos] / _SQRT2), dtype=float)
            - np.asarray(_erfc(-lo_b[~pos] / _SQRT2), dtype=float)
        )
    return out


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


def _validate_model_contract(model, contract):
    if not isinstance(model, GBM):
        raise TypeError("Model must be a GBM instance.")
    if not isinstance(contract, DownAndOutPut):
        raise TypeError("Contract must be a DownAndOutPut instance.")
    if model.spot <= contract.barrier:
        raise ValueError("Spot must be strictly above the barrier.")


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
    d2_x_minus_d_x = (strike / s) * (phi_k - phi_b) + ((strike - barrier) / (s * s)) * z_b * phi_b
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

    # Step 1: exact log-price density and its (x0, x0^2, sigma) derivatives on the grid.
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

    # Final step [t_{m-1}, t_m] integrated in closed form.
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


def continuous_down_and_out_put(model, contract, *, bgk_shift=False):
    """Closed-form continuous down-and-out put (optionally with BGK discrete shift).

    Broadie, Glasserman and Kou (1997) shift a lower barrier by
    exp(-beta * sigma * sqrt(T / m)) with beta = -zeta(1/2) / sqrt(2 pi).
    """
    _validate_model_contract(model, contract)
    barrier = contract.barrier
    if bgk_shift:
        # beta = -zeta(1/2) / sqrt(2 pi) = 0.5825971579390107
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
