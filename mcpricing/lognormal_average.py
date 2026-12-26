"""Put on a weighted average of jointly lognormal prices: known part, remainder, smoothing.

    A = sum w_i exp(Y_i),   log G = sum w_i Y_i,   Y normal with any covariance, w_i > 0, sum w_i = 1.

The split of conditioning.py uses only A >= G, so it holds for this A:

    (K - A)^+ = (K - A) 1{G < K} + (A - K)^+ 1{G < K}.

An Asian put (one stock, several dates), a basket put (several stocks, one date) and a put on the
time average of a basket differ only in the mean, covariance and weights that ``basket`` builds.

Smoothing integrates over x = (log G - M) / s with the rest of Y held fixed: Y_i = alpha_i + b_i x
with b_i = Cov(Y_i, log G) / s. For one stock every b_i is positive, A increases with x and the band
G < K < A is one interval. In a basket b_i is negative for a price that tends to fall when the average
rises. A is then large at both ends. log A(x) is still convex, so {A <= K} is one interval (x1, x2)
or empty, and the band is all of x < x_G outside it: (-inf, x1) and (x2, x_G). Integrating only the
piece next to x_G would leave a bias. The derivation is in docs/notes/baskets.md.
"""
from dataclasses import dataclass
from functools import cached_property
import math
import numpy as np

from .asian import _Moments, _validate_count
from .conditioning import NODES, WEIGHTS, SplitEstimate, remainder
from .gbm import validate_times
from .quadrature import rule
from .scaling import GainPrediction, _gains, leading_terms

REACH = 9.0                                    # standard deviations; the normal tail beyond is 1e-19


def _phi(x):
    return 0.5*math.erfc(-x/math.sqrt(2))


@dataclass(frozen=True)
class LognormalAverage:
    mean: np.ndarray                           # of the log-prices Y
    covariance: np.ndarray                     # of Y, positive definite
    weights: np.ndarray                        # positive, with sum 1
    discount: float = 1.0

    def __post_init__(self):
        for name in ("mean", "covariance", "weights"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        n = len(self.weights)
        if self.mean.shape != (n,) or self.covariance.shape != (n, n):
            raise ValueError("Mean, covariance and weights must have matching sizes.")
        if not np.all(self.weights > 0) or abs(self.weights.sum()-1) > 1e-12:
            raise ValueError("Weights must be positive and sum to one.")

    @cached_property
    def root(self):
        return np.linalg.cholesky(self.covariance)

    @cached_property
    def centre(self):
        return float(self.weights @ self.mean)                           # M, the mean of log G

    @cached_property
    def sd(self):
        return math.sqrt(self.weights @ self.covariance @ self.weights)  # s

    @cached_property
    def loadings(self):
        return self.covariance @ self.weights/self.sd                    # b

    @cached_property
    def forwards(self):
        return np.exp(self.mean+0.5*np.diag(self.covariance))

    def logs(self, normals):
        """Log-prices (prices, paths) from independent standard normals of the same shape."""
        return self.mean[:, None]+self.root @ normals

    def averages(self, logs):
        return self.weights @ np.exp(logs), np.exp(self.weights @ logs)


def basket(spots, weights, volatilities, correlation, times, *, rate=0.0, dividends=0.0):
    """The average over ``times`` of sum w_i S_i(t) under Black-Scholes, paid at the last date.

    One time gives a basket, one stock an Asian average. The prices are ordered by date, then stock.
    """
    times = validate_times(times)
    spots, vols, dividends, weights = np.broadcast_arrays(*map(np.atleast_1d, (spots, volatilities, dividends, weights)))
    drift = rate-dividends-0.5*vols**2
    mean = (np.log(spots)+np.multiply.outer(times, drift)).ravel()
    covariance = np.kron(np.minimum.outer(times, times), np.outer(vols, vols)*np.asarray(correlation))
    return LognormalAverage(mean, covariance, np.tile(weights/len(times), len(times)), math.exp(-rate*times[-1]))


def levelled(average):
    """The same A with weights proportional to w_i F_i, so that all prices have one forward.

    This is another geometric average, also below A. Differences between the forwards no longer
    add to the spread of the log-prices.
    """
    weights = average.weights*average.forwards
    weights /= weights.sum()
    return LognormalAverage(average.mean+np.log(average.weights/weights), average.covariance, weights, average.discount)


def known_part(average, strike):
    """Discounted E[(K - A) 1{G < K}]. Weighting by exp(Y_i) shifts the mean of log G by s b_i."""
    d = (math.log(strike)-average.centre)/average.sd
    prices = sum(w*f*_phi(d-b) for w, f, b in zip(average.weights, average.forwards, average.loadings))
    return average.discount*(strike*_phi(d)-prices)


def geometric_put(average, strike):
    d = (math.log(strike)-average.centre)/average.sd
    return average.discount*(strike*_phi(d)-math.exp(average.centre+0.5*average.sd**2)*_phi(d-average.sd))


def predicted_gains(average, strike):
    """Leading-order gains over plain Monte Carlo per path; see scaling.py. Refuses R < 1."""
    ratio, gains = _gains(leading_terms((average.mean-math.log(strike))[None], average.covariance[None], average.weights)[:, 0])
    return GainPrediction(ratio, tuple(map(float, gains)), (0.0, 0.0, 0.0))


def _edge(alpha, beta, start, limit, tolerance=1e-7):
    """First zero of h(x) = log sum exp(alpha + beta x) on the way from ``start`` to ``limit``, for each path.

    h is convex, so from a point with h > 0 Newton's method moves towards the zero without passing it.
    If h stops falling first there is no zero, and the answer is ``limit``. A path with h <= 0 at the
    start stays there. As in conditioning.py, one more step follows once h < ``tolerance``.
    """
    side, x = math.copysign(1, limit-start), np.full(alpha.shape[1], start)
    for _ in range(100):
        terms = np.exp(alpha+beta*x)
        average = terms.sum(axis=0)
        h, slope = np.log(average), side*(beta*terms).sum(axis=0)/average
        step = np.where(slope < 0, h/np.where(slope < 0, -slope, 1), np.inf)
        x = side*np.minimum(side*x+np.where(h > 0, step, 0), side*limit)
        if np.all((h < tolerance) | (x == limit)):
            return x
    raise ArithmeticError("Newton's method for the edge of the band did not converge.")


def _band(average, strike, logs):
    """(alpha, beta, lower, x1, x2, upper): the band is (lower, x1) and (x2, upper) in x.

    Prices are in units of the strike and contain their weights: A / K = sum exp(alpha + beta x).
    ``lower`` and ``upper`` cut off normal tails of 1e-19. If A > K throughout, x1 = x2.
    """
    beta, top = average.loadings, (math.log(strike)-average.centre)/average.sd
    lower, upper = min(0, top, beta.min())-REACH, min(top, max(0, beta.max())+REACH)
    x = (average.weights @ logs-average.centre)/average.sd
    beta = beta[:, None]
    alpha = logs-beta*x+np.log(average.weights/strike)[:, None]
    right = _edge(alpha, beta, upper, lower)
    left = _edge(alpha, beta, lower, upper) if beta.min() < 0 else np.full(len(x), lower)
    return alpha, beta, lower, left, np.maximum(left, right), upper


def _integral(alpha, beta, low, high):
    """Integral of (A / K - 1) times the normal density over (low, high), for each path.

    Six Gauss-Legendre nodes for an interval up to one standard deviation long, 48 for a longer one.
    """
    half = 0.5*(high-low)
    values = np.zeros(len(half))
    short = half <= 0.5
    for chosen, (nodes, weights) in ((short & (half > 0), (NODES, WEIGHTS)), (~short, rule(48))):
        if not chosen.any():
            continue
        pick = slice(None) if chosen.all() else np.flatnonzero(chosen)
        a, start, h = alpha[:, pick], low[pick], half[pick]
        for node, weight in zip(nodes, weights):
            x = start+h*(1+node)
            values[pick] += weight*h*(np.exp(a+beta*x).sum(axis=0)-1)*np.exp(-0.5*x*x)
    return values/math.sqrt(2*math.pi)


def smoothed_remainder(average, strike, logs):
    """E[(A - K)^+ 1{G < K}] given the part of the log-prices that is independent of G, undiscounted."""
    alpha, beta, lower, left, right, upper = _band(average, strike, logs)
    ends = np.full(len(left), lower), np.full(len(left), upper)
    values = _integral(alpha, beta, right, ends[1])
    if np.any(left > lower):
        values += _integral(alpha, beta, ends[0], left)
    return strike*values


def price_put(average, strike, *, n_paths, seed, smooth=True, block_size=4096):
    """The known part plus the mean of the simulated remainder: an unbiased estimate of the put.

    One observation is one draw of all prices. Nothing is tuned, so there is no pilot run.
    """
    _validate_count(n_paths, "Path count")
    _validate_count(block_size, "Block size", 1)
    rng, moments = np.random.default_rng(seed), _Moments(1)
    for start in range(0, n_paths, block_size):
        logs = average.logs(rng.standard_normal((len(average.weights), min(block_size, n_paths-start))))
        moments.update(smoothed_remainder(average, strike, logs) if smooth else remainder(strike, *average.averages(logs)))
    known, error = known_part(average, strike), math.sqrt(float(moments.covariance[0, 0])/n_paths)
    return SplitEstimate(known+average.discount*float(moments.mean[0]), average.discount*error, known, n_paths)
