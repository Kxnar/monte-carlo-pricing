"""Float64 check for the smoothed Asian price, independent of the six nodes."""
import math

import numpy as np


def _mass(low, top):
    """Normal probability between endpoints, subtracting in the nearer tail."""
    scale = np.where(low >= 0, math.sqrt(.5), -math.sqrt(.5))

    def erfc(x):
        return np.fromiter(map(math.erfc, x.flat), float, x.size).reshape(x.shape)

    return .5*np.abs(erfc(low*scale)-erfc(top*scale))


def cdf_remainder(spot, strike, means, sds, normals, *, counts=None):
    """Undiscounted check on the same draws, including the far-tail branch.

    Completing the square translates each asset's normal by beta. The
    subtraction of asset and cash terms can lose precision on narrow bands.
    """
    m = len(means)
    weights = np.arange(m, 0, -1)[:, None]/m
    cov = np.cumsum(weights*sds**2, axis=0)
    sd = np.sqrt(cov.mean(axis=0))
    live = sd > 0
    logs = np.cumsum(means, axis=0)+math.log(spot/strike)
    result = np.zeros_like(sd)
    fixed = ~live & (logs.mean(axis=0) < 0)
    result[fixed] = strike*np.maximum(0, np.expm1(logs[:, fixed]).mean(axis=0))
    if not live.any():
        return result
    beta = cov[:, live]/sd[live]
    noise = np.cumsum(sds[:, live]*normals[:, live], axis=0)
    alpha = logs[:, live]+noise-beta*(noise.mean(axis=0)/sd[live])
    top = -logs[:, live].mean(axis=0)/sd[live]
    low = top.copy()
    # Constant initial fixings can already cover the strike at minus infinity.
    unbounded = np.zeros(len(top), dtype=bool)
    if np.any(beta[0] == 0):
        unbounded = np.exp(np.where(beta == 0, alpha, -np.inf)).sum(axis=0) >= m
        if counts is not None:
            counts["root_exp"] += beta.size
    low[unbounded] = -np.inf
    moving = np.flatnonzero(~unbounded)
    for _ in range(60):
        if not len(moving):
            break
        b = beta[:, moving]
        stocks = np.exp(alpha[:, moving]+b*low[moving])
        avg = stocks.mean(axis=0)
        low[moving] -= np.log(avg)*avg/(stocks*b).mean(axis=0)
        if counts is not None:
            counts["root_exp"] += m*len(moving)
        moving = moving[abs(avg-1) > 1e-12]
    if len(moving):
        raise ArithmeticError("CDF check could not locate the arithmetic boundary.")
    assets = np.exp(alpha+.5*beta**2)*_mass(low-beta, top-beta)
    result[live] = strike*(assets.mean(axis=0)-_mass(low, top))
    if counts is not None:
        counts["exp"] += m*len(top)
        counts["erfc"] += 2*(m+1)*len(top)
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite conditional CDF check.")
    return result
