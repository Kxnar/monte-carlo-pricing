"""Deterministic reference for the discretely monitored arithmetic Asian put under GBM.

Write X_k for the independent normal log-returns between fixings. The sum of
fixings nests,

    m A / S_0 = e^{X_1} (1 + e^{X_2} (1 + ... (1 + e^{X_m}))),

so with L_m = X_m and L_k = X_k + log(1 + e^{L_{k+1}}) the average is
A = S_0 e^{L_1} / m, and the density of each L_k follows from the next one by a
one-dimensional integral (the recursion of Carverhill and Clewlow, 1990):

    f_k(x) = integral phi_k(x - log(1 + e^u)) f_{k+1}(u) du.

Two choices make this accurate to near rounding error. The first return is
integrated in closed form, so the payoff kink never meets the grid: given
L_2 = u the average is lognormal and the put is a Black formula. What remains
is a smooth, rapidly decaying integrand on the whole line, for which the plain
trapezoidal rule converges faster than any power of the step.

The answer has no sampling error. The reported ``refinement`` is the change
when the grid is made finer and wider; it is a numerical diagnostic, not a
standard error.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class AsianReference:
    price: float
    delta: float
    gamma: float
    vega: float
    refinement: float        # largest change in the price or a Greek on the finer grid
    mass_error: float        # |integral of the density - 1|
    forward_error: float     # relative error in E[average], known exactly
    grid_points: int


_erfc = np.frompyfunc(math.erfc, 1, 1)


def _cdf(x):
    return 0.5*_erfc(-np.asarray(x, dtype=float)/math.sqrt(2)).astype(float)


def _pdf(x):
    return np.exp(-0.5*x*x)/math.sqrt(2*math.pi)


def _softplus(u):
    return np.logaddexp(0.0, u)


def _grid(drifts, variances, step, width):
    """Range outside which L = log(sum of exp of partial sums) has negligible mass.

    L is a function of independent normals whose gradient has norm at most
    sqrt(total variance), so P(|L - E L| > w sd) <= 2 exp(-w^2/2). Jensen's
    inequality bounds E L from both sides.
    """
    mean = np.cumsum(drifts)
    variance = np.cumsum(variances)
    sd = math.sqrt(variance[-1])
    low = math.log(len(mean))+mean.mean()-width*sd
    high = np.logaddexp.reduce(mean+0.5*variance)+width*sd
    return low+step*np.arange(math.ceil((high-low)/step)+1)


def _solve(model, contract, points_per_sd, width):
    dt = np.diff(contract.fixing_times, prepend=0.0)
    sigma, m = model.volatility, len(dt)
    carry = model.rate-model.dividend
    drifts, sds = (carry-0.5*sigma**2)*dt, sigma*np.sqrt(dt)
    # log(1 + e^u) has branch points at +-i pi, so the step must also be small against one.
    step = min(float(sds.min()), 1.0)/points_per_sd

    if m == 1:
        nodes, density, density_vega = np.zeros(1), np.ones(1), np.zeros(1)
        multiple, weight = np.ones(1), 1.0
    else:
        nodes = _grid(drifts[-1:], sds[-1:]**2, step, width)
        z = (nodes-drifts[-1])/sds[-1]
        density = _pdf(z)/sds[-1]
        density_vega = density*((z*z-1)/sigma-z*math.sqrt(dt[-1]))
        for k in range(m-2, 0, -1):
            new = _grid(drifts[k:], sds[k:]**2, step, width)
            shifted = _softplus(nodes)+drifts[k]
            f, g = np.empty(len(new)), np.empty(len(new))
            for start in range(0, len(new), 512):
                z = (new[start:start+512, None]-shifted)/sds[k]
                kernel = _pdf(z)*(step/sds[k])
                f[start:start+512] = kernel @ density
                # d/dsigma acts on the transition density and on the later density.
                g[start:start+512] = kernel @ density_vega + (
                    kernel*((z*z-1)/sigma-z*math.sqrt(dt[k]))) @ density
            nodes, density, density_vega = new, f, g
        multiple, weight = 1+np.exp(nodes), step

    # Black put on spot c = S_0 (1 + e^u) / m over the first interval.
    c = model.spot*multiple/m
    growth, discount = math.exp(carry*dt[0]), math.exp(-model.rate*contract.maturity)
    d2 = (np.log(c/contract.strike)+drifts[0])/sds[0]
    d1 = d2+sds[0]
    put = contract.strike*_cdf(-d2)-c*growth*_cdf(-d1)
    put_delta = -growth*_cdf(-d1)
    put_gamma = growth*_pdf(d1)/(c*sds[0])
    put_vega = c*growth*_pdf(d1)*math.sqrt(dt[0])

    scale = multiple/m
    integrate = lambda values, f: weight*float(np.dot(values, f))
    forward = float(np.mean(np.exp(carry*np.asarray(contract.fixing_times))))
    return dict(price=discount*integrate(put, density),
                delta=discount*integrate(put_delta*scale, density),
                gamma=discount*integrate(put_gamma*scale**2, density),
                vega=discount*(integrate(put_vega, density)+integrate(put, density_vega)),
                mass_error=abs(integrate(np.ones_like(c), density)-1),
                forward_error=abs(growth*integrate(scale, density)/forward-1),
                grid_points=len(nodes))


def asian_put_reference(model, contract, *, points_per_sd=3.0, width=9.0):
    """Price, delta, gamma and vega (per unit volatility) by recursive quadrature.

    Work grows with fixings times the square of the grid size, and the grid
    must resolve the shortest interval between fixings.
    """
    if not points_per_sd >= 1 or not width > 0:
        raise ValueError("Use at least one point per standard deviation and a positive width.")
    coarse = _solve(model, contract, points_per_sd, width)
    fine = _solve(model, contract, 1.5*points_per_sd, width+1)
    refinement = max(abs(fine[key]-coarse[key]) for key in ("price", "delta", "gamma", "vega"))
    return AsianReference(refinement=refinement, **fine)
