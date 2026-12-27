"""Arithmetic Asian put split into an exactly known part and a small remainder.

Let A and G be the arithmetic and geometric averages. A >= G, so the put pays
nothing when G >= K, and

    (K - A)^+ = (K - A) 1{G < K}  +  (A - K)^+ 1{G < K}.
                known mean           remainder, nonzero only if G < K < A

This is Curran's (1994) conditioning on the geometric average. The mean of the
first term is a one-dimensional integral or better, because G and each stock
price S_j have a tractable joint law: jointly lognormal under GBM, and with a
closed transform under Heston. Only the remainder is simulated.

Compared with the geometric put as a control variate, there is no coefficient to
fit and so no pilot run. The first term is also a lower bound on the price.

Why the remainder is small. Write V for the variance of the log-prices across the
fixings of one path. Then A - G is close to G V / 2, which is of order sigma^2 T.
The geometric control leaves that much noise on every path that ends in the
money. The remainder is confined to a band of that width in G, which a path hits
with probability of order sigma sqrt(T).

Smoothing. Only a few paths in a thousand land in that band. When the log-returns
are normal given some conditioning variables (none under GBM, the variance path
under Heston), G can be integrated out: write the normals as a multiple x of the
direction that moves log G plus an orthogonal part. For a fixed orthogonal part A
is an increasing function of x, so the band is one interval in x and the
conditional mean of the remainder is a smooth one-dimensional integral. Every path
then contributes. Dingec, Sak and Hormann (2015) combine a control variate with
conditional Monte Carlo in this way for several models, Heston among them.
"""
from dataclasses import dataclass
import math
import numpy as np

from . import native
from .asian import _Moments, _validate_count
from .conditional_cdf import cdf_remainder
from .heston import _riccati, half_line
from .heston_paths import return_moments

NODES, WEIGHTS = np.polynomial.legendre.leggauss(6)


@dataclass(frozen=True)
class SplitEstimate:
    price: float
    standard_error: float     # sampling error only, not the time-stepping bias
    known_part: float         # exact, and a lower bound on the price
    n_paths: int
    numerical_error: float | None = None  # mean absolute paired integration difference


def remainder(strike, arithmetic, geometric):
    """(A - K)^+ 1{G < K}, undiscounted. Its mean plus the known part is the put."""
    return np.where(geometric < strike, np.maximum(arithmetic-strike, 0), 0)


def _check_gbm_band(model, times, strikes):
    """Screen for a wide integration band on the zero-residual GBM path.

    At the normal coordinate where G reaches the strike, step back two
    standard deviations. If A still exceeds the strike, even the central
    path has a wide band. This is a conservative diagnostic, not an error
    bound for every residual draw.
    """
    times = np.asarray(times)
    mu = (model.rate-model.dividend-.5*model.volatility**2)*times
    weights = np.arange(len(times), 0, -1)/len(times)
    covariance = model.volatility**2*np.cumsum(np.diff(times, prepend=0.)*weights)
    sd = math.sqrt(covariance.mean())
    if sd == 0:
        raise ValueError("GBM log-average variance underflowed.")
    beta = covariance/sd
    for strike in strikes:
        offset = math.log(model.spot/strike)+mu
        top = -offset.mean()/sd
        if np.logaddexp.reduce(offset+beta*(top-2)) > math.log(len(times)):
            raise ValueError("GBM integration band too wide for six-node smoothing. "
                             "Use an unsmoothed estimator or the deterministic reference.")


def gbm_known_part(model, contract):
    """Discounted E[(K - A) 1{G < K}] under GBM.

    log G is normal with mean M and variance s^2. Weighting by S_j / E[S_j] shifts
    its mean by Cov(log S_j, log G), which gives each E[S_j 1{G < K}].
    """
    times = np.asarray(contract.fixing_times)
    covariance = model.volatility**2*np.minimum.outer(times, times).mean(axis=1)
    carry = model.rate-model.dividend
    mean = math.log(model.spot)+(carry-0.5*model.volatility**2)*times.mean()
    sd = math.sqrt(covariance.mean())
    below = lambda shift: 0.5*math.erfc((shift+mean-math.log(contract.strike))/(sd*math.sqrt(2)))
    stocks = sum(model.spot*math.exp(carry*t)*below(c) for t, c in zip(times, covariance))/len(times)
    return math.exp(-model.rate*contract.maturity)*(contract.strike*below(0.0)-stocks)


def _joint_transforms(model, times, z):
    """E[(G/S_0)^z] and the average over j of E[(S_j/S_0) (G/S_0)^z].

    As in heston.log_geometric_transform, the return on interval k (from 0) has
    weight z (m - k) / m. The factor S_j adds one to the weight of every interval up
    to j. Going backwards, the row for S_j therefore follows the plain row until
    interval j and separates from it there.
    """
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    A = D = np.zeros((1, len(z)), dtype=complex)            # row 0 is the plain transform
    for k in range(m-1, -1, -1):
        A, D = np.vstack((A, A[:1])), np.vstack((D, D[:1]))
        extra = np.ones((len(A), 1))
        extra[0] = 0
        step, D = _riccati(model, z*(m-k)/m+extra, D, gaps[k])
        A = A+step
    values = np.exp(A+D*model.v0)
    return values[0], values[1:].mean(axis=0)


def _check_moments(model, times, c):
    """Raise unless every moment used on the line Re z = c is finite.

    For real a and b the solution of the Riccati equation blows up where

        f(s) = cosh(d s / 2) + (beta - xi^2 b) / d sinh(d s / 2)

    first reaches zero. For real d that happens at most once and f stays negative
    afterwards, so the sign at the end of the interval decides. For d = i delta the
    first zero is at delta s / 2 = angle of the point (-(beta - xi^2 b), delta).
    A value on the line is bounded by the one on the real axis.
    """
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    D = np.zeros(1)
    for k in range(m-1, -1, -1):
        D = np.append(D, D[0])
        a = c*(m-k)/m+np.append(0.0, np.ones(len(D)-1))
        beta = model.kappa-model.rho*model.xi*a
        p, square = beta-model.xi**2*D, beta*beta-model.xi**2*(a*a-a)
        d = np.sqrt(np.abs(square))
        x = 0.5*d*gaps[k]
        # exp(-x) f, which cannot overflow; d = 0 is the limit 1 + p s / 2.
        real = 0.5*(1+np.exp(-2*x))+0.5*p*np.where(x > 1e-9, -np.expm1(-2*x)/np.where(d > 0, d, 1), gaps[k])
        if not np.all(np.where(square >= 0, real > 0, np.arctan2(d, -p) > x)):
            raise ArithmeticError("A moment of the average is infinite for these parameters and dates.")
        D = _riccati(model, a.astype(complex), D.astype(complex), gaps[k])[1].real


def heston_known_part(model, contract, *, tolerance=1e-9, backend="auto"):
    """Discounted E[(K - A) 1{G < K}] under the exact Heston dynamics.

    With Y = log(G / S_0), k = log(K / S_0) and a vertical line Re z = c,

        1/(2 pi i) * integral of e^{z (Y - k)} / z dz  =  1{Y > k}       if c > 0,
                                                       = -1{Y < k}       if c < 0.

    Taking expectations against K - A turns the left side into the transforms
    above. The line is placed at c = 1/2, or at -1/2 for positive correlation:
    the moments needed there have orders in [0, 3/2] and [-1/2, 1], and for that
    sign of the correlation the ones outside [0, 1] are the less likely to be
    infinite. Infinite ones are detected and refused. ``tolerance`` is relative
    to the spot; see heston.half_line.
    """
    if native.use_native(backend):
        return native.heston_known_part(model, contract, tolerance=tolerance)
    c = 0.5 if model.rho <= 0 else -0.5
    k = math.log(contract.strike/model.spot)
    times = np.asarray(contract.fixing_times)
    _check_moments(model, times, c)

    def integrand(u):
        z = c+1j*u
        plain, stocks = _joint_transforms(model, times, z)
        return (np.exp(-z*k)/z*(contract.strike*plain-model.spot*stocks))[None]/math.pi

    integral = float(half_line(integrand, tolerance*model.spot)[0][0])
    if c > 0:                                               # E[(K - A) 1{G > K}]: take it from E[K - A]
        forward = model.spot*float(np.mean(np.exp((model.rate-model.dividend)*times)))
        integral = contract.strike-forward-integral
    else:
        integral = -integral
    return math.exp(-model.rate*contract.maturity)*integral


def _band(spot, strike, means, sds, normals, tolerance=1e-7):
    """Where the remainder of each path is nonzero, along the direction of log G.

    Returns (live, alpha, beta, s, centre, low, top, dead) in the notation of smoothed_remainder, with
    prices in units of the strike: log(S_j / K) = alpha + beta x, low = x_A, top = x_G. ``live`` holds
    the indices of the paths these arrays describe. A path whose variance stays at zero has no
    direction left, and G is known. ``dead`` is None or the indices of those paths and their log(S_j / S_0).
    """
    m = len(means)
    weights = (np.arange(m, 0, -1)/m)[:, None]
    s = np.sqrt(np.sum((weights*sds)**2, axis=0))
    centre = np.sum(weights*means, axis=0)+math.log(spot/strike)       # M - log K
    # Beyond 38 standard deviations the normal density is below 1e-313.
    flat = (s == 0) | (np.abs(centre) > 38*s)
    live, dead = np.flatnonzero(~flat), None
    if len(live) < len(s):
        dead = np.flatnonzero(flat), np.cumsum(means[:, flat]+sds[:, flat]*normals[:, flat], axis=0)
        means, sds, normals, s, centre = means[:, live], sds[:, live], normals[:, live], s[live], centre[live]
    if not len(live):
        return live, None, None, s, centre, None, None, dead
    direction = weights*sds/s
    alpha = np.cumsum(means+sds*(normals-direction*np.sum(direction*normals, axis=0)), axis=0)+math.log(spot/strike)
    beta = np.cumsum(sds*direction, axis=0)
    top = -centre/s
    low = top.copy()
    for _ in range(50):
        stocks = np.exp(alpha+beta*low)                                 # S_j / K
        average = stocks.mean(axis=0)
        low -= np.log(average)*average/(beta*stocks).mean(axis=0)
        if np.max(average) < 1+tolerance:
            return live, alpha, beta, s, centre, low, top, dead
    raise ArithmeticError("Newton's method for the edge of the band did not converge.")


def smoothed_remainder(spot, strike, means, sds, normals, *, tolerance=1e-7, backend="auto"):
    """E[(A - K)^+ 1{G < K}] given everything but the direction of log G, undiscounted.

    ``means`` and ``sds`` (fixings, paths) are the conditional moments of the
    log-returns, ``normals`` independent standard normals of the same shape. With
    w_i = (m - i + 1) / m the weight of return i in log G and s its conditional
    standard deviation, the direction is u_i = w_i sd_i / s and

        log S_j = alpha_j + beta_j x,   log G = M + s x,   x standard normal,

    where alpha holds the normals with their component along u removed. A >= G, so
    A reaches K at some x_A <= x_G, where G does. Newton's method on the convex
    function log A(x) starts at x_G and falls towards x_A without passing it. It takes
    one more step once A / K - 1 < ``tolerance``, which leaves about its square. The
    integral over [x_A, x_G] uses six Gauss-Legendre nodes: the interval is short
    and the integrand analytic.
    """
    if native.use_native(backend):
        return native.smoothed_remainder(spot, strike, means, sds, normals, tolerance=tolerance)
    live, alpha, beta, _, _, low, top, dead = _band(spot, strike, means, sds, normals, tolerance)
    values = np.zeros(means.shape[1])
    if dead is not None:
        flat, logs = dead
        values[flat] = remainder(strike, spot*np.exp(logs).mean(axis=0), spot*np.exp(logs.mean(axis=0)))
    if not len(live):
        return values
    half = 0.5*(top-low)
    total = 0.0
    for node, weight in zip(NODES, WEIGHTS):
        x = low+half*(1+node)
        total = total+weight*(np.exp(alpha+beta*x).mean(axis=0)-1)*np.exp(-0.5*x*x)
    values[live] = strike*half*total/math.sqrt(2*math.pi)
    return values


def price_heston_asian(model, contract, *, n_paths, seed, steps=1, scheme="exact", smooth=True, block_size=4096,
                       backend="auto", diagnostics=False):
    """Arithmetic Asian put under Heston: the known part plus a simulated remainder.

    Estimates the put for the scheme's own law of the remainder with ``steps``
    variance steps per fixing interval; the known part is exact for the
    continuous-time model. The time-stepping bias is therefore that of the
    remainder alone, not of the price. One observation is one path. Nothing is
    tuned, so there is no pilot run. With smoothing, diagnostics=True reports
    the discounted mean absolute path difference from a second integral.
    """
    if diagnostics and not smooth:
        raise ValueError("Integration diagnostics require smoothing.")
    discrepancy = 0.
    _validate_count(n_paths, "Path count")
    _validate_count(block_size, "Block size", 1)
    compiled = native.use_native(backend)
    choice = "native" if compiled else "numpy"
    rng, moments = np.random.default_rng(seed), _Moments(1)
    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths-start)
        if compiled:
            means, sds, normals = native.heston_block(model, contract.fixing_times, steps, n, rng, scheme)
        else:
            parts = [(mean[0], sd[0], rng.standard_normal(n))
                     for mean, sd in return_moments(model, contract.fixing_times, (steps,), n, rng, scheme)]
            means, sds, normals = (np.array(x) for x in zip(*parts))
        if smooth:
            values = smoothed_remainder(model.spot, contract.strike, means, sds, normals, backend=choice)
            if diagnostics:
                check = cdf_remainder(model.spot, contract.strike, means, sds, normals)
                discrepancy += abs(values-check).sum()
        else:
            logs = np.cumsum(means+sds*normals, axis=0)
            values = remainder(contract.strike, model.spot*np.exp(logs).mean(axis=0), model.spot*np.exp(logs.mean(axis=0)))
        moments.update(values[:, None])
    discount = math.exp(-model.rate*contract.maturity)
    known = heston_known_part(model, contract, backend=choice)
    return SplitEstimate(known+discount*float(moments.mean[0]),
                         discount*math.sqrt(float(moments.covariance[0, 0])/n_paths), known, n_paths,
                         float(discount*discrepancy/n_paths) if diagnostics else None)
