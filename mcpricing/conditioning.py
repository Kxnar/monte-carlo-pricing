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
"""
import math
import numpy as np

from .heston import _riccati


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


def heston_known_part(model, contract, *, h=0.1, tail=1e-15, block=256):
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
