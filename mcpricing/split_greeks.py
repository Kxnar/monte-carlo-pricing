"""Delta, gamma and vega of an arithmetic Asian put from the split of conditioning.py.

One run gives the price and all three. They are derivatives of the known part, which is a formula
or a Fourier integral, plus derivatives of the smoothed remainder, path by path.

The remainder jumps from A - K to zero where G crosses K, so it cannot be differentiated on a path
as it stands. Write it instead as an integral over y = log(G / K). For a path with log-prices l_j
(relative to K), regressing on log G gives the path that has log G = y, and

    remainder = K * integral over y < 0 of (A(y) - 1)^+ f(y) dy,
    A(y) = mean over j of exp(l_j - B_j (log G - y)),   B_j = Cov(l_j, log G) / Var(log G),

with f the normal density of log G. Now the edge y = 0 does not move with the parameters, and every
derivative can be taken under the integral. At the other edge A = 1, so it adds nothing to a first
derivative and one term to a second.

Spot. With u = log S_0, each l_j moves by 1 and log G too, so at fixed y the log-prices move by
c_j = 1 - B_j, whose mean is zero. That is why the derivative is small: a move of the spot is almost
all a move of log G, which the density takes in full.

Vega here is the derivative with respect to a relative change of all volatilities: sigma dP/dsigma under
GBM. Under Heston the whole path of the volatility is multiplied, which is the same as v_0 and theta
times 1 + 2 e and xi times 1 + e. The variance path is then multiplied too, for every random number, so
that this derivative is exact for the scheme as well.
"""
from dataclasses import dataclass, replace
import math
import numpy as np

from . import native
from .asian import _Moments, _validate_count
from .conditional_cdf import cdf_remainder
from .conditioning import _check_gbm_band, NODES, WEIGHTS, _band, _check_moments, _joint_transforms, heston_known_part
from .gbm import GBM
from .heston import half_line
from .heston_paths import return_moments


@dataclass(frozen=True)
class GreekEstimate:
    price: float
    delta: float
    gamma: float
    vega: float               # sigma dP/dsigma, all volatilities changed by the same factor
    standard_errors: tuple    # of the four, sampling error only
    known: tuple              # the four from the known part alone
    n_paths: int
    numerical_error: float | None = None  # price only


def remainder_derivatives(spot, strike, means, sds, normals, scale_means, scale_sds, *, backend="auto"):
    """The smoothed remainder and three derivatives, shape (4, paths), undiscounted.

    Rows: the value of conditioning.smoothed_remainder; its first and second derivative in
    u = log S_0; its derivative in a parameter that moves ``means`` and ``sds`` at the rates
    ``scale_means`` and ``scale_sds``. A path without any variance left has G known; there the jump
    at G = K is ignored.
    """
    if native.use_native(backend):
        return native.remainder_derivatives(spot, strike, means, sds, normals, scale_means, scale_sds)
    live, alpha, beta, s, centre, low, top, dead = _band(spot, strike, means, sds, normals)
    values = np.zeros((4, means.shape[1]))
    if dead is not None:
        flat, logs = dead[0], dead[1]+math.log(spot/strike)
        inside = np.where(logs.mean(axis=0) < 0, np.exp(logs).mean(axis=0) > 1, False)
        stocks = np.exp(logs)*inside
        moved = np.cumsum(scale_means[:, flat]+scale_sds[:, flat]*normals[:, flat], axis=0)
        slope = stocks.mean(axis=0)
        values[:, flat] = strike*np.array([slope-inside, slope, slope, (stocks*moved).mean(axis=0)])
    if not len(live):
        return values
    if dead is not None:
        means, sds, normals, scale_means, scale_sds = (x[:, live] for x in (means, sds, normals, scale_means, scale_sds))
    m = len(means)
    weights = (np.arange(m, 0, -1)/m)[:, None]
    loading = beta/s                                                    # B_j
    c = 1-loading
    # At fixed y: d l_j - B_j d(log G) - (d B_j) (log G - y), split into a constant and a multiple of x.
    moved = np.cumsum(scale_means+scale_sds*normals, axis=0)
    scale_centre, scale_s = np.sum(weights*scale_means, axis=0), np.sum(weights**2*sds*scale_sds, axis=0)/s
    scale_loading = (2*np.cumsum(weights*sds*scale_sds, axis=0)-2*loading*s*scale_s)/s**2
    noise = np.sum(weights*sds*normals, axis=0)                         # log G less its mean
    fixed = moved-loading*moved.mean(axis=0)-scale_loading*noise
    half, total = 0.5*(top-low), 0.0
    for node, weight in zip(NODES, WEIGHTS):
        x = low+half*(1+node)
        stocks = np.exp(alpha+beta*x)
        excess, first = stocks.mean(axis=0)-1, (stocks*c).mean(axis=0)
        move = (stocks*(fixed+scale_loading*s*x)).mean(axis=0)
        rows = np.array([excess, first+excess*x/s, (stocks*c*c).mean(axis=0)+2*first*x/s+excess*(x*x-1)/s**2,
                         move+excess*(x*scale_centre+(x*x-1)*scale_s)/s])
        total = total+weight*np.exp(-0.5*x*x)*rows
    total *= half
    stocks = np.exp(alpha+beta*low)                                     # the edge where A = K
    total[2] += (stocks*c).mean(axis=0)**2/(stocks*beta).mean(axis=0)*np.exp(-0.5*low*low)
    values[:, live] = strike*total/math.sqrt(2*math.pi)
    return values


def _gbm_known(model, contract):
    """Value, both derivatives in log S_0 and sigma d/dsigma of E[(K - A) 1{G < K}], discounted."""
    times = np.asarray(contract.fixing_times)
    unit = np.minimum.outer(times, times).mean(axis=1)                  # Cov(log S_j, log G) / sigma^2
    root = math.sqrt(unit.mean())
    s, drift = model.volatility*root, model.rate-model.dividend-0.5*model.volatility**2
    h = (math.log(contract.strike/model.spot)-drift*times.mean())/s
    shift = model.volatility*unit/root
    x = np.append(h, h-shift)
    below = 0.5*np.array([math.erfc(-v/math.sqrt(2)) for v in x])
    density = np.exp(-0.5*x*x)/math.sqrt(2*math.pi)
    moved = model.volatility*times.mean()/root-h-np.append(0.0, shift)  # sigma d x / dsigma
    money = np.append(contract.strike, -model.spot*np.exp((model.rate-model.dividend)*times)/len(times))
    stock = np.append(0.0, np.ones(len(times)))                         # proportional to the spot
    rows = (below, stock*below-density/s, stock*(below-2*density/s)-x*density/s**2, density*moved)
    return math.exp(-model.rate*contract.maturity)*np.array([money @ row for row in rows])


def scaled(model, factor):
    """The model with its path of volatilities multiplied by ``factor``."""
    if isinstance(model, GBM):
        return replace(model, volatility=model.volatility*factor)
    return replace(model, v0=model.v0*factor**2, theta=model.theta*factor**2, xi=model.xi*factor)


def _heston_known(model, contract, tolerance=1e-9, bump=0.02, backend="auto"):
    """The same four under Heston.

    The spot enters the integral of conditioning.heston_known_part through S_0 and exp(-z log(K / S_0)),
    so a derivative in log S_0 multiplies one term by z and the other by z + 1. The derivative in the
    volatility is a central difference of the integral, extrapolated from two bumps.
    """
    if native.use_native(backend):
        val, first, second = native.heston_known_derivatives(model, contract, tolerance=tolerance)
        known = lambda factor: native.heston_known_part(scaled(model, factor), contract, tolerance=tolerance)
        slope = lambda h: (known(math.exp(h))-known(math.exp(-h)))/(2*h)
        return np.array([val, first, second, (4*slope(bump/2)-slope(bump))/3])
    c = 0.5 if model.rho <= 0 else -0.5
    k, times = math.log(contract.strike/model.spot), np.asarray(contract.fixing_times)
    _check_moments(model, times, c)

    def integrand(u):
        z = c+1j*u
        plain, stocks = _joint_transforms(model, times, z)
        front = np.exp(-z*k)/z/math.pi
        return np.array([front*(contract.strike*z**n*plain-model.spot*(z+1)**n*stocks) for n in (1, 2)])

    first, second = -half_line(integrand, tolerance*model.spot)[0]
    if c > 0:
        forward = model.spot*float(np.mean(np.exp((model.rate-model.dividend)*times)))
        first, second = first-forward, second-forward
    known = lambda factor: heston_known_part(scaled(model, factor), contract, tolerance=tolerance, backend="numpy")
    slope = lambda h: (known(math.exp(h))-known(math.exp(-h)))/(2*h)
    discount = math.exp(-model.rate*contract.maturity)
    return np.array([heston_known_part(model, contract, tolerance=tolerance, backend="numpy"),
                     discount*first, discount*second, (4*slope(bump/2)-slope(bump))/3])


def scale_moments(model, gaps, means, sds):
    """Derivatives of the conditional moments of the log-returns in the log of the volatility level.

    With I the integrated variance of an interval and J the part of its return that the variance
    path explains, means = carry + J - I / 2 and sds^2 = (1 - rho^2) I. Scaling the volatility
    scales J once and I twice.
    """
    rho = 0.0 if isinstance(model, GBM) else model.rho
    if abs(rho) == 1:
        raise ValueError("The integrated variance cannot be recovered if |rho| = 1.")
    area = sds**2/(1-rho**2)
    return means-(model.rate-model.dividend)*gaps[:, None]-0.5*area, sds


def price_with_greeks(model, contract, *, n_paths, seed, steps=1, scheme="exact", block_size=4096,
                      backend="auto", diagnostics=False):
    """Price, delta, gamma and vega of an arithmetic Asian put under GBM or Heston.

    ``steps`` and ``scheme`` are those of conditioning.price_heston_asian and are ignored under GBM.
    diagnostics=True checks integration of the price only.
    """
    discrepancy = 0.
    _validate_count(n_paths, "Path count")
    _validate_count(block_size, "Block size", 1)
    compiled = native.use_native(backend)
    choice = "native" if compiled else "numpy"
    if isinstance(model, GBM):
        _check_gbm_band(model, contract.fixing_times, (contract.strike,))
    gaps = np.diff(contract.fixing_times, prepend=0.0)
    rng, moments = np.random.default_rng(seed), _Moments(4)
    z_buf = np.empty((len(gaps), min(block_size, n_paths))) if compiled and isinstance(model, GBM) else None
    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths-start)
        if isinstance(model, GBM):
            shape = (len(gaps), n)
            means = np.broadcast_to(((model.rate-model.dividend-0.5*model.volatility**2)*gaps)[:, None], shape)
            sds = np.broadcast_to(model.volatility*np.sqrt(gaps)[:, None], shape)
            normals = rng.standard_normal(out=z_buf) if (z_buf is not None and n == z_buf.shape[1]) else rng.standard_normal(shape)
        elif compiled:
            means, sds, normals = native.heston_block(model, contract.fixing_times, steps, n, rng, scheme)
        else:
            parts = [(mean[0], sd[0], rng.standard_normal(n))
                     for mean, sd in return_moments(model, contract.fixing_times, (steps,), n, rng, scheme)]
            means, sds, normals = (np.array(x) for x in zip(*parts))
        args = model.spot, contract.strike, means, sds, normals
        rows = remainder_derivatives(*args, *scale_moments(model, gaps, means, sds), backend=choice)
        moments.update(rows.T)
        if diagnostics:
            discrepancy += abs(rows[0]-cdf_remainder(*args)).sum()
    # From (value, d/du, d2/du2, scale) to (price, delta, gamma, vega), u = log S_0.
    to_greeks = np.array([[1, 0, 0, 0], [0, 1/model.spot, 0, 0], [0, -1/model.spot**2, 1/model.spot**2, 0], [0, 0, 0, 1]])
    discount = math.exp(-model.rate*contract.maturity)
    known = to_greeks @ (_gbm_known(model, contract) if isinstance(model, GBM)
                         else _heston_known(model, contract, backend=choice))
    values = known+discount*(to_greeks @ moments.mean)
    errors = discount*np.sqrt(np.diag(to_greeks @ moments.covariance @ to_greeks.T)/n_paths)
    return GreekEstimate(*map(float, values), tuple(map(float, errors)), tuple(map(float, known)), n_paths,
                         float(discount*discrepancy/n_paths) if diagnostics else None)
