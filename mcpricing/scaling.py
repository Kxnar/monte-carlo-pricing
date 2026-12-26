"""How much the three estimators of conditioning.py gain, predicted without simulating a price.

Let Y_i be log-prices with weights w_i, log G = sum w_i Y_i, and V = sum w_i (Y_i - log G)^2 their
spread on one path. Then A = sum w_i exp(Y_i) = G (1 + V/2 + ...). To leading order in the spread:

    control   where G < K the two puts differ by G V / 2; the best coefficient removes the part
              that is linear in the payoff of the geometric put.
    split     at G = K the band between G and A has height D = K V / 2, and G has a density f
              there. The remainder has mean f E[D^2] / 2 and second moment f E[D^3] / 3.
    smoothed  given V the remainder averages to f D^2 / 2.

With L = Var(log G), D is of order E[V] and f of order 1 / sqrt(L), while the variance of the put is
of order L. The gains are therefore of order R^2, R^3 and R^4 with the single ratio

    R = sqrt(L) / E[V].

For an Asian option with fixed relative fixing dates, as h = sigma sqrt(T) tends to zero, assume
log(K/S) and (r-q)T are O(h). Then E[V] and L are of order h^2, giving powers 1, 3/2 and 2 of
1 / (sigma^2 T). They need the forwards to differ by less than the noise; otherwise V has a part that
does not shrink with it. The expansion itself needs a band narrower than the noise of log G. It says
nothing about R < 1, where the split can be worse than plain Monte Carlo, and such cases are refused.

The constants are averages over normals. Given log G, V is a quadratic form in normals, so its moments
follow from its cumulants. Under Heston this holds given the variance path, and the averages are taken
over simulated variance paths.
"""
from dataclasses import dataclass
import math
import numpy as np

from .gbm import GBM
from .heston_paths import return_moments
from .quadrature import rule


@dataclass(frozen=True)
class GainPrediction:
    ratio: float               # R, the standard deviation of log G over the mean spread
    gains: tuple               # variance of the put over that of: control, split, smoothed split
    standard_errors: tuple     # of the gains, from the variance paths; zero under GBM


def leading_terms(mean, covariance, weights):
    """Averages from which the gains follow, one column per row of ``mean``.

    ``mean`` (rows, n) and ``covariance`` (rows, n, n) describe normal log-prices relative to
    the strike: K = 1. A row is one variance path; averages over rows are averages over paths.
    """
    w = np.asarray(weights)
    centre = mean @ w
    with_g = covariance @ w                                              # Cov(Y_i, log G)
    variance = np.maximum(with_g @ w, 1e-300)
    sd = np.sqrt(variance)
    slope = with_g/variance[:, None]
    rest = (covariance-variance[:, None, None]*slope[:, :, None]*slope[:, None, :])*w     # Cov(Y | log G) W
    powers = [rest]
    for _ in range(3):
        powers.append(powers[-1] @ rest)
    traces = [np.trace(p, axis1=1, axis2=2)[:, None] for p in powers]

    def spread_moments(z):
        """E[V], ..., E[V^4] given that log G is z (rows, points) standard deviations from its mean."""
        offset = (mean-centre[:, None])[:, :, None]+((slope-1)*sd[:, None])[:, :, None]*z[:, None, :]
        k, image = [], w[:, None]*offset
        for n in (1, 2, 3, 4):
            k.append(2**(n-1)*math.factorial(n-1)*(traces[n-1]+n*np.sum(offset*image, axis=1)))
            image = rest.swapaxes(1, 2) @ image
        a, b, c, d = k
        return a, b+a*a, c+3*a*b+a**3, d+4*a*c+3*b*b+6*a*a*b+a**4

    at_strike = -centre/sd
    nodes, node_weights = rule(48)
    half = 0.5*(np.clip(at_strike, -9, 9)+9)[:, None]
    z = half*(1+nodes)-9
    density = half*node_weights*np.exp(-0.5*z*z)/math.sqrt(2*math.pi)
    g = np.exp(centre[:, None]+sd[:, None]*z)
    first, second = spread_moments(z)[:2]
    average = lambda values: np.sum(density*values, axis=1)              # over G < K
    f = np.exp(-0.5*at_strike**2)/math.sqrt(2*math.pi)/sd
    d2, d3, d4 = (x[:, 0]/2**n for n, x in zip((2, 3, 4), spread_moments(np.clip(at_strike, -40, 40)[:, None])[1:]))
    spread = ((np.einsum("kii->ki", covariance)+mean**2) @ w)-variance-centre**2
    return np.array([average(1-g), average((1-g)**2), average(g*first/2), average((1-g)*g*first/2),
                     average(g*g*second/4), f*d2/2, f*d3/3, (f/2)**2*d4, spread, centre, variance+centre**2])


def _gains(averages):
    put, put2, gap, put_gap, gap2, remainder, remainder2, smoothed2, spread, centre, centre2 = averages
    control, shared, noise = put2-put**2, put_gap-put*gap, gap2-gap**2
    total = control-2*shared+noise                                       # Var of the arithmetic put
    left = noise-shared**2/control
    ratio = float(math.sqrt(centre2-centre**2)/spread)
    if ratio < 1:
        raise ValueError("The two averages differ by more than their common noise; the leading order does not apply.")
    return ratio, np.array([total/left, total/(remainder2-remainder**2), total/(smoothed2-remainder**2)])


def predicted_gains(model, contract, *, n_paths=65536, seed=0, groups=16):
    """Leading-order gains for an arithmetic Asian put, against plain Monte Carlo per path.

    GBM needs no simulation. Under Heston ``n_paths`` variance paths are drawn, with one step per
    fixing interval, and the standard errors come from a jackknife over ``groups``.
    """
    times = np.asarray(contract.fixing_times)
    m = len(times)
    if m < 2:
        raise ValueError("With one fixing the two puts are the same.")
    start, weights = math.log(model.spot/contract.strike), np.full(m, 1/m)
    minimum = np.minimum.outer(np.arange(m), np.arange(m))

    def terms(means, variances):
        """From the conditional moments (rows, fixings) of the log-returns, which are independent."""
        total, block = 0.0, max(1, 2**19//m**2)                          # a few matrices of at most 4 MB
        for i in range(0, len(means), block):
            covariance = np.cumsum(variances[i:i+block], axis=1)[:, minimum]
            total = total+leading_terms(start+np.cumsum(means[i:i+block], axis=1), covariance, weights).sum(axis=1)
        return total/len(means)

    if isinstance(model, GBM):
        gaps = np.diff(times, prepend=0.0)[None]
        ratio, gains = _gains(terms((model.rate-model.dividend-0.5*model.volatility**2)*gaps, model.volatility**2*gaps))
        return GainPrediction(ratio, tuple(map(float, gains)), (0.0, 0.0, 0.0))
    rng, parts = np.random.default_rng(seed), []
    for _ in range(groups):
        means, sds = zip(*return_moments(model, times, (1,), n_paths//groups, rng, "exact"))
        parts.append(terms(np.concatenate(means).T, np.concatenate(sds).T**2))
    ratio, gains = _gains(np.mean(parts, axis=0))
    without = np.array([_gains((np.sum(parts, axis=0)-p)/(groups-1))[1] for p in parts])
    return GainPrediction(ratio, tuple(map(float, gains)),
                          tuple(map(float, np.sqrt((groups-1)*without.var(axis=0)))))
