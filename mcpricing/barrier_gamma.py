"""Price, delta and gamma of a discrete down-and-out put under GBM.

Integrate the first Gaussian increment conditional on every later move, or
sample the first-transition density score directly. See docs/FIRST_SHOCK.md.
"""

import math
from dataclasses import dataclass

import numpy as np

from .barrier import (
    _VectorMoments,
    _discount,
    _inv_mills_and_log_sf,
    _normal_pdf,
    _normal_prob_interval,
    _steps,
    _validate_count,
    _validate_model_contract,
)
from .quadrature import rule


@dataclass(frozen=True)
class BarrierGammaEstimate:
    method: str
    price: float
    delta: float
    gamma: float
    price_se: float
    delta_se: float
    gamma_se: float
    independent_samples: int
    normal_draws: int
    integer_choices: int = 0


def _log_ratio(a, b):
    return math.log1p((a - b) / b) if abs(a - b) < b / 2 else math.log(a) - math.log(b)


def _endpoints(model, contract, tail):
    """Lower Z, upper Z and log(K/A) for the common first shock."""
    dt, mu, sd = _steps(model, contract)
    if tail.ndim != 2 or tail.shape[1] != len(dt) - 1 or not np.isfinite(tail).all():
        raise ValueError("Expected one finite increment per date after the first")
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sd)) or min(sd) <= 0:
        raise ValueError("Unrepresentable transition parameters")
    # Include R_1 = 0 in the minimum. No path matrix beyond the input is needed.
    last, minimum = np.zeros((2, len(tail)))
    for i in range(1, len(dt)):
        last += mu[i] + sd[i] * tail[:, i - 1]
        np.minimum(last, minimum, out=minimum)
    return _limits(model, contract, last, minimum, last - minimum, mu[0], float(sd[0]))


def _cycle_tail(n, steps, mu, s, rng):
    """Sample (M, R−M) by random permutation cycles. See docs/BARRIER_CYCLES.md."""
    minimum, recovery = np.zeros((2, n))
    live = np.arange(n)
    remaining = np.full(n, steps)
    choices = 0
    while len(live):
        lengths = rng.integers(1, remaining, endpoint=True)
        moves = mu * lengths + s * np.sqrt(lengths) * rng.standard_normal(len(live))
        minimum[live] += np.minimum(moves, 0.)
        recovery[live] += np.maximum(moves, 0.)
        choices += len(live)
        remaining -= lengths
        keep = remaining > 0
        live, remaining = live[keep], remaining[keep]
    return minimum, recovery, choices


def _limits(model, contract, last, minimum, recovery, mu, s):
    lower = (_log_ratio(contract.barrier, model.spot) - mu - minimum) / s
    upper = (_log_ratio(contract.strike, model.spot) - mu - last) / s
    # Compute the width independently of spot to avoid subtracting two close
    # standardized limits in a path with almost no profitable outcomes.
    gap = _log_ratio(contract.strike, contract.barrier) - recovery
    return lower, upper, gap, s


def _scores(z, s, spot):
    return z / (spot * s), ((z - s) * z - 1) / (spot * s) ** 2


def _sampled(model, contract, endpoints, z):
    lower, upper, gap, s = endpoints
    paid = (gap > 0) & (lower < z) & (z < upper)
    payoff = np.zeros_like(lower)
    payoff[paid] = -_discount(model, contract) * contract.strike * np.expm1(
        s * (z[paid] - upper[paid])
    )
    delta, gamma = _scores(z, s, model.spot)
    return np.array([payoff, payoff * delta, payoff * gamma])


def _narrow(upper, gap, s, spot, discounted_strike):
    # In a very short interval the two closed-form terms can cancel to
    # working precision. Integrate the smooth score on a unit interval instead.
    x, weights = rule(12)
    t = (x + 1) / 2
    z = upper[:, None] - (gap / s)[:, None] * t
    weighted = (
        -discounted_strike * np.expm1(-gap[:, None] * t) * _normal_pdf(z)
        * (gap / (2 * s))[:, None] * weights
    )
    delta, gamma = _scores(z, s, spot)
    return np.array([a.sum(axis=1) for a in (weighted, weighted * delta, weighted * gamma)])


def _put_terms(lo, hi, s, gap):
    """Return conditional price and truncated stock expectation, both divided by K."""
    p = _normal_prob_interval(lo, hi)
    # F/K = exp(s²/2 - s U). For a tiny first move, integrate the
    # derivative of the shifted probability instead of subtracting two
    # CDF differences that can agree to nearly all working digits.
    log_ratio = s * (.5 * s - hi)
    if s < 1e-4:
        x, weights = rule(4)
        shift = .5 * s * (x + 1.)
        change = .5 * s * (
            (_normal_pdf(hi[:, None] - shift) - _normal_pdf(lo[:, None] - shift))
            @ weights
        )
        shifted = p - change
        correction = shifted * np.expm1(log_ratio)
        return change - correction, shifted + correction

    # Avoid multiplying an overflowing forward by an underflowing CDF.
    # exp(s²/2 - s U) Φ(x-s) = exp(s(x-U)) φ(x) / λ(s-x).
    far = s - hi > 35
    mass = np.empty_like(p)
    if far.any():
        upper_mills = _inv_mills_and_log_sf(s - hi[far])[0]
        lower_mills = _inv_mills_and_log_sf(s - lo[far])[0]
        mass[far] = (_normal_pdf(hi[far]) / upper_mills
                     - np.exp(-gap[far]) * _normal_pdf(lo[far]) / lower_mills)
    rest = ~far
    shifted = _normal_prob_interval(lo[rest] - s, hi[rest] - s)
    mass[rest] = np.exp(log_ratio[rest]) * shifted
    return p - mass, mass


def _integrated(model, contract, endpoints):
    lower, upper, gap, s = endpoints
    spot = model.spot
    result = np.zeros((3, len(lower)))
    k = _discount(model, contract) * contract.strike
    narrow = (gap > 0) & (gap < .02 * s)
    if narrow.any():
        result[:, narrow] = _narrow(upper[narrow], gap[narrow], s, spot, k)
    active = (gap > 0) & ~narrow
    if active.any():
        lo, hi = lower[active], upper[active]
        price, mass = _put_terms(lo, hi, s, gap[active])
        jump = -np.expm1(-gap[active])
        density = _normal_pdf(lo)
        # In the far tail both masses can be subnormal. The last ulp
        # of their difference can have the wrong sign.
        price[(price < 0) & (price > -np.finfo(float).tiny)] = 0.
        result[0, active] = k * price
        result[1, active] = k * (jump * density / s - mass) / spot
        result[2, active] = k * (
            s * (_normal_pdf(hi) - density) + jump * lo * density
        ) / (spot * s) ** 2
    return result


def paired_observations(model, contract, normals):
    """Return score and conditional arrays shaped (price/delta/gamma, paths).

    Each row of normals contains independent standard normal increments in
    time order. The second method ignores column zero. A pair shares the tail.
    """
    _validate_model_contract(model, contract)
    z = np.asarray(normals, dtype=float)
    if z.ndim != 2 or z.shape[1] != len(contract.monitoring_times) or not np.isfinite(z).all():
        raise ValueError("Expected finite normal draws of shape (paths, monitoring dates)")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        endpoints = _endpoints(model, contract, z[:, 1:])
        return _sampled(model, contract, endpoints, z[:, 0]), _integrated(model, contract, endpoints)


def estimate_barrier_gamma(model, contract, *, n_paths, seed, method="conditional", block_size=4096):
    """Estimate discounted price and both spot derivatives with pointwise SEs.

    One observation is an independent vector of increments. Conditional
    sampling draws m-1 normals per path, versus m for the score method.
    For equally spaced dates, "cycles" samples the same conditional law
    with one normal and one bounded integer choice per permutation cycle.
    Changing its block size changes the stream. With one date both forms
    of conditional sampling are deterministic and use no draws.
    """
    _validate_model_contract(model, contract)
    _validate_count(n_paths, "Paths")
    _validate_count(block_size, "Block size", 1)
    if method not in ("conditional", "score", "cycles"):
        raise ValueError("Expected 'conditional', 'score' or 'cycles'")
    score = method == "score"
    columns = len(contract.monitoring_times) - int(not score)
    rng = np.random.default_rng(seed)
    moments = _VectorMoments(3)
    choices = 0
    if method == "cycles" and columns:
        dt, drift, sd = _steps(model, contract)
        tolerance = 8 * np.finfo(float).eps * contract.maturity
        if np.any(np.abs(dt - contract.maturity / len(dt)) > tolerance):
            raise ValueError("Cycle sampling requires equally spaced monitoring dates")
        mu, s = float(drift[0]), float(sd[0])
        if not math.isfinite(mu) or not math.isfinite(s) or s <= 0:
            raise ValueError("Unrepresentable transition parameters")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if not columns:
            endpoints = _endpoints(model, contract, np.empty((1, 0)))
            values = _integrated(model, contract, endpoints)[:, 0]
            return BarrierGammaEstimate(method, *map(float, values), 0., 0., 0., 0, 0)
        for start in range(0, n_paths, block_size):
            n = min(block_size, n_paths - start)
            if method == "cycles":
                minimum, recovery, count = _cycle_tail(n, columns, mu, s, rng)
                endpoints = _limits(model, contract, minimum + recovery, minimum, recovery, mu, s)
                moments.update(*_integrated(model, contract, endpoints))
                choices += count
                continue
            z = rng.standard_normal((n, columns))
            endpoints = _endpoints(model, contract, z[:, int(score):])
            if score:
                values = _sampled(model, contract, endpoints, z[:, 0])
            else:
                values = _integrated(model, contract, endpoints)
            moments.update(*values)
    return BarrierGammaEstimate(
        method, *map(float, moments.mean), *map(float, moments.standard_errors()),
        moments.n, choices if method == "cycles" else moments.n * columns, choices
    )
