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

from .asian import _Moments, _validate_count
from .heston import _riccati
from .heston_paths import return_moments

NODES, WEIGHTS = np.polynomial.legendre.leggauss(6)


@dataclass(frozen=True)
class SplitEstimate:
    price: float
    standard_error: float     # sampling error only, not the time-stepping bias
    known_part: float         # exact, and a lower bound on the price
    n_paths: int


def remainder(strike, arithmetic, geometric):
    """(A - K)^+ 1{G < K}, undiscounted. Its mean plus the known part is the put."""
    return np.where(geometric < strike, np.maximum(arithmetic-strike, 0), 0)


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


def heston_known_part(model, contract, *, h=0.1, tail=1e-12, block=256):
    """Discounted E[(K - A) 1{G < K}] under the exact Heston dynamics.

    With Y = log(G / S_0), k = log(K / S_0) and a vertical line Re z = c,

        1/(2 pi i) * integral of e^{z (Y - k)} / z dz  =  1{Y > k}       if c > 0,
                                                       = -1{Y < k}       if c < 0.

    Taking expectations against K - A turns the left side into the transforms
    above. The trapezoidal rule with step h errs by about exp(-2 pi |c| / h), from
    the pole at zero. The line is placed at c = 1/2, or at -1/2 for positive
    correlation: the moments needed there have orders in [0, 3/2] and [-1/2, 1],
    and for that sign of the correlation the ones outside [0, 1] are the less
    likely to be infinite. Infinite ones are detected and refused.
    """
    c = 0.5 if model.rho <= 0 else -0.5
    k = math.log(contract.strike/model.spot)
    times = np.asarray(contract.fixing_times)
    _check_moments(model, times, c)
    total, start, peak = 0.0, 0, 0.0
    while True:
        u = h*np.arange(start, start+block)
        z = c+1j*u
        plain, stocks = _joint_transforms(model, times, z)

        values = np.exp(-z*k)/z*(contract.strike*plain-model.spot*stocks)
        weights = np.full(block, h)
        if start == 0:
            weights[0] = 0.5*h
        total += float(weights @ values.real)
        size = np.abs(values)*np.maximum(1, u)
        peak = max(peak, float(size.max()))
        start += block
        if size[-32:].max() < tail*peak:
            break
        if start > 2**18:
            raise ArithmeticError("The Fourier integral did not decay; the maturity may be too short.")
    integral = total/math.pi
    if c > 0:                                               # E[(K - A) 1{G > K}]: take it from E[K - A]
        forward = model.spot*float(np.mean(np.exp((model.rate-model.dividend)*times)))
        integral = contract.strike-forward-integral
    else:
        integral = -integral
    return math.exp(-model.rate*contract.maturity)*integral


def smoothed_remainder(spot, strike, means, sds, normals, *, tolerance=1e-12):
    """E[(A - K)^+ 1{G < K}] given everything but the direction of log G, undiscounted.

    ``means`` and ``sds`` (fixings, paths) are the conditional moments of the
    log-returns, ``normals`` independent standard normals of the same shape. With
    w_i = (m - i + 1) / m the weight of return i in log G and s its conditional
    standard deviation, the direction is u_i = w_i sd_i / s and

        log S_j = alpha_j + beta_j x,   log G = M + s x,   x standard normal,

    where alpha holds the normals with their component along u removed. A >= G, so
    A reaches K at some x_A <= x_G, where G does. Newton's method on the convex
    function log A(x) starts at x_G and falls towards x_A without passing it. The
    integral over [x_A, x_G] uses six Gauss-Legendre nodes: the interval is short
    and the integrand analytic.
    """
    m = len(means)
    weights = (np.arange(m, 0, -1)/m)[:, None]
    s = np.sqrt(np.sum((weights*sds)**2, axis=0))
    centre = np.sum(weights*means, axis=0)+math.log(spot/strike)       # M - log K
    # A path whose variance stays at zero has no direction left: G is known.
    # Beyond 38 standard deviations the normal density is below 1e-313.
    values = np.zeros(means.shape[1])
    flat = np.abs(centre) > 38*s
    if np.any(flat):
        logs = np.cumsum(means[:, flat]+sds[:, flat]*normals[:, flat], axis=0)
        values[flat] = remainder(strike, spot*np.exp(logs).mean(axis=0), spot*np.exp(logs.mean(axis=0)))
    live = np.flatnonzero(~flat)
    if not len(live):
        return values
    if len(live) < len(s):
        means, sds, normals, s, centre = means[:, live], sds[:, live], normals[:, live], s[live], centre[live]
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
            break
    else:
        raise ArithmeticError("Newton's method for the edge of the band did not converge.")
    half = 0.5*(top-low)
    total = 0.0
    for node, weight in zip(NODES, WEIGHTS):
        x = low+half*(1+node)
        total = total+weight*(np.exp(alpha+beta*x).mean(axis=0)-1)*np.exp(-0.5*x*x)
    values[live] = strike*half*total/math.sqrt(2*math.pi)
    return values


def price_heston_asian(model, contract, *, n_paths, seed, steps=1, scheme="exact", smooth=True, block_size=4096):
    """Arithmetic Asian put under Heston: the known part plus a simulated remainder.

    Estimates the put for the scheme's own law of the remainder with ``steps``
    variance steps per fixing interval; the known part is exact for the
    continuous-time model. The time-stepping bias is therefore that of the
    remainder alone, not of the price. One observation is one path. Nothing is
    tuned, so there is no pilot run.
    """
    _validate_count(n_paths, "Path count")
    _validate_count(block_size, "Block size", 1)
    rng, moments = np.random.default_rng(seed), _Moments(1)
    for start in range(0, n_paths, block_size):
        n = min(block_size, n_paths-start)
        parts = [(mean[0], sd[0], rng.standard_normal(n))
                 for mean, sd in return_moments(model, contract.fixing_times, (steps,), n, rng, scheme)]
        means, sds, normals = (np.array(x) for x in zip(*parts))
        if smooth:
            values = smoothed_remainder(model.spot, contract.strike, means, sds, normals)
        else:
            logs = np.cumsum(means+sds*normals, axis=0)
            values = remainder(contract.strike, model.spot*np.exp(logs).mean(axis=0), model.spot*np.exp(logs.mean(axis=0)))
        moments.update(values[:, None])
    discount = math.exp(-model.rate*contract.maturity)
    known = heston_known_part(model, contract)
    return SplitEstimate(known+discount*float(moments.mean[0]),
                         discount*math.sqrt(float(moments.covariance[0, 0])/n_paths), known, n_paths)


def predicted_gains(model, contract, *, points=20001):
    """Leading-order variance reductions under GBM: (geometric control, split, smoothed split).

    With V the variance of the log-prices across the fixings of one path,
    A = G (1 + V / 2 + ...). Given log G the log-prices are normal, so V is a quadratic
    form in normals and its cumulants are known. For small sigma sqrt(T):

    control   where G < K the two puts differ by G V / 2. One integral over log G gives the
              variance left by the best coefficient. Order 1 / (sigma^2 T).
    split     at G = K the band has height D = K V / 2, and G has a density f there. The
              remainder has second moment f E[D^3] / 3. Order (sigma^2 T)^(-3/2).
    smoothed  given V the remainder averages to f D^2 / 2. Order (sigma^2 T)^(-2).

    The relative error of each is of order sigma sqrt(T).
    """
    times = np.asarray(contract.fixing_times)
    m = len(times)
    if m < 2:
        raise ValueError("With one fixing the two puts are the same.")
    drift = (model.rate-model.dividend-0.5*model.volatility**2)*times
    covariance = model.volatility**2*np.minimum.outer(times, times)
    sd = math.sqrt(covariance.mean())
    slope = covariance.mean(axis=1)/sd**2
    rest = covariance-sd**2*np.outer(slope, slope)                      # of the log-prices, given log G
    traces = [np.trace(np.linalg.matrix_power(rest, n)) for n in (1, 2, 3, 4)]

    def moments(z):
        """E[V], ..., E[V^4] given that log G is z standard deviations from its mean."""
        # Deviation of each conditional mean from their average: V is the mean square.
        offset = (drift-drift.mean())[:, None]+(slope-1)[:, None]*sd*z
        k, image = [], offset
        for n in (1, 2, 3, 4):
            k.append(2**(n-1)*math.factorial(n-1)/m**n*(traces[n-1]+n*np.sum(offset*image, axis=0)))
            image = rest @ image
        a, b, c, d = k
        return a, b+a*a, c+3*a*b+a**3, d+4*a*c+3*b*b+6*a*a*b+a**4

    z = np.linspace(-9, 9, points)
    density = np.exp(-0.5*z*z)
    density /= density.sum()
    first, second = moments(z)[:2]
    geometric = model.spot*np.exp(drift.mean()+sd*z)
    control = np.maximum(contract.strike-geometric, 0)
    half = 0.5*geometric*(geometric < contract.strike)
    gap = half*first
    average = lambda x: float(density @ x)
    covary = lambda x, y: average(x*y)-average(x)*average(y)
    noise = average(half**2*second)-average(gap)**2
    total = covary(control, control)-2*covary(control, gap)+noise
    left = noise-covary(control, gap)**2/covary(control, control)

    at_strike = (math.log(contract.strike/model.spot)-drift.mean())/sd
    at_density = math.exp(-0.5*at_strike**2)/math.sqrt(2*math.pi)/(contract.strike*sd)
    d2, d3, d4 = (float(x[0])*(0.5*contract.strike)**n
                  for n, x in zip((2, 3, 4), moments(np.array([at_strike]))[1:]))
    split = at_density*d3/3-(at_density*d2/2)**2
    smoothed = (at_density/2)**2*(d4-d2**2)
    return total/left, total/split, total/smoothed
