"""Two independent checks of a conditional Asian remainder. No pricing imports."""
import math
from itertools import accumulate

import numpy as np


def exact(spot, strike, means, sds, normals):
    """One path, 50 decimal digits. Condition by regressing levels on their sum."""
    import mpmath as mp

    with mp.workdps(50):
        spot, strike = mp.mpf(float(spot)), mp.mpf(float(strike))
        mu, sd, z = ([mp.mpf(float(x)) for x in row] for row in (means, sds, normals))
        m = len(mu)
        drift = list(accumulate(mu))
        noise = list(accumulate(v*r for v, r in zip(sd, z)))
        cov = list(accumulate((m-i)*v*v for i, v in enumerate(sd)))
        length = mp.sqrt(sum(cov))
        k = mp.log(strike/spot)
        if not length:
            return float(max(0, spot*sum(map(mp.exp, drift))/m-strike) if sum(drift) < m*k else 0)
        top = (m*k-sum(drift))/length
        slopes = [v/length for v in cov]
        projection = sum(noise)/length
        intercept = [a+n-b*projection for a, n, b in zip(drift, noise, slopes)]

        target = m*strike/spot
        if sum(mp.exp(a) for a, b in zip(intercept, slopes) if not b) >= target:
            low = -mp.inf
        else:
            # A is convex and increasing. Newton from the upper boundary
            # stays above the root. Solve in stock levels at high precision.
            low = top
            for _ in range(100):
                stocks = [mp.exp(a+b*low) for a, b in zip(intercept, slopes)]
                excess = sum(stocks)-target
                if abs(excess) < target*mp.mpf("1e-44"):
                    break
                low -= excess/sum(b*v for b, v in zip(slopes, stocks))
            else:
                raise ArithmeticError("High-precision boundary did not converge")

        def mass(shift):
            # Use the nearer tail for both endpoints.
            d = mp.sqrt(2) if low >= shift else -mp.sqrt(2)
            return abs(mp.erfc((low-shift)/d)-mp.erfc((top-shift)/d))/2

        assets = sum(mp.exp(a+b*b/2)*mass(b) for a, b in zip(intercept, slopes))
        return float(spot*assets/m-strike*mass(0))


def direct(spot, strike, means, sds, normals):
    """Integrate the original positive payoff, using bisection and short panels.

    The lower truncation is 12 standard deviations below the cash density's
    peak. The upper truncation is 12 above even the furthest tilted density's
    peak. The cross-check with exact() includes this truncation error.
    """
    w = np.arange(len(means), 0, -1)[:, None]*sds
    norm = np.linalg.norm(w, axis=0)
    u = w/np.where(norm == 0, 1., norm)
    residual = normals-u*(u*normals).sum(axis=0)
    start = np.cumsum(means+sds*residual, axis=0)+math.log(spot/strike)
    slope = np.cumsum(sds*u, axis=0)
    top = -start.mean(axis=0)/np.where(norm == 0, 1., slope.mean(axis=0))
    result = np.zeros(len(top))
    fixed = (norm == 0) & (start.mean(axis=0) < 0)
    result[fixed] = strike*np.maximum(0, np.expm1(start[:, fixed]).mean(axis=0))
    hi = np.minimum(top, 12+slope[-1])

    def gap(x):
        return np.expm1(a+b*x).mean(axis=0)

    active = np.flatnonzero((norm > 0) & (hi > -12))
    a, b = start[:, active], slope[:, active]
    active = active[gap(hi[active]) > 0]
    if not len(active):
        return result
    a, b = start[:, active], slope[:, active]
    end = hi[active]
    left, right = np.full_like(end, -12.), end
    for _ in range(55):
        mid = (left+right)/2
        positive = gap(mid) > 0
        left, right = np.where(positive, left, mid), np.where(positive, mid, right)
    panels = np.maximum(1, np.ceil((end-right)/2).astype(int))
    half = (end-right)/(2*panels)
    nodes, weights = np.polynomial.legendre.leggauss(16)
    total = np.zeros_like(end)
    for j in range(panels.max()):
        for x, weight in zip(nodes, weights):
            t = right+half*(2*j+1+x)
            total += np.where(j < panels, weight*np.maximum(gap(t), 0)*np.exp(-t*t/2), 0.)
    result[active] = strike*half*total/math.sqrt(2*math.pi)
    return result


def check_reference(expected, actual):
    if not math.isfinite(expected) or not math.isclose(expected, actual, abs_tol=1e-10+1e-11*abs(expected),
                                                       rel_tol=0):
        raise ArithmeticError(f"Conditional reference mismatch: {expected} vs {actual}")
