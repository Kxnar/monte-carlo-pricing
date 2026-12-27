"""Sobol' coordinates for the smoothed remainder of an arithmetic Asian put.

conditioning.smoothed_remainder integrates out x, the normal along the unit vector u that moves
log G. What is left depends on the m normals n of the log-returns only through their part
orthogonal to u, so m - 1 coordinates are enough. A Householder reflection H with H e_1 = -u
sends y in R^(m-1) to H (0, y), which is standard normal on the complement of u:

    H = I - v v^T / (1 + u_1),   v = u + e_1,   since |v|^2 = 2 (1 + u_1).

All components of u are positive, so 1 + u_1 > 1 and H is a smooth function of u.

Which coordinate should come first? Let W_j be the deviation of log S_j from its conditional mean
given log G. As log G is the mean of the log S_j, the W_j sum to zero. Their covariance is

    C = L (I - u u^T) L^T,   L_ji = sd_i for i <= j,

of rank m - 1, and any B with B B^T = C is a construction of the path, W = B y. The remainder is
governed by the spread sum_j W_j^2 of the log-prices, and principal components of C make that a
weighted sum of squares y_1^2, y_2^2, ... with the largest weights first.

Tails. The remainder grows with |y|, like y_1^4 before exponential terms take over. A scrambled
net puts one point in the cell of width 1/n next to 0 and to 1, and there the integrand still
varies by more than a constant. Those two cells alone leave an error of order 1/n or more, however
smooth the integrand is inside. Drawing the leading coordinates from a wider normal, with the
likelihood ratio as a weight, makes the integrand fall to zero at both ends.
"""
from dataclasses import replace
import math

import numpy as np

from . import native
from .conditional_cdf import cdf_remainder
from .conditioning import _check_gbm_band, gbm_known_part, heston_known_part, smoothed_remainder
from .gbm import GBM
from .heston_paths import return_moments
from .qmc import _estimate, _validate_construction, _validate_int, brownian_matrix, randomised_means

WIDENED, SCALE = 2, 1.3         # leading return coordinates drawn from N(0, SCALE^2)


def reflect(direction, y):
    """H (0, y): normals orthogonal to ``direction`` (m, 1 or paths) from ``y`` (m - 1, paths)."""
    first, rest = direction[0], direction[1:]
    along = np.sum(rest * y, axis=0)
    return np.vstack((-along * np.ones(y.shape[1]), y - rest * (along / (1 + first))))


def complement_matrix(times, sds, construction):
    """Matrix Q of shape (m, m - 1) with orthonormal columns orthogonal to u.

    Normals n = Q y give the return deviations sds * n, whose running sums W follow
    ``construction``: increments fixes the path forward in time, bridge the last fixing first and
    then midpoints, pca the principal components of C. In the first two each coordinate settles
    one more fixing, and the last fixing in the order follows from sum_j W_j = 0.
    """
    _validate_construction(construction)
    sds = np.asarray(sds, dtype=float)
    m = len(sds)
    u = np.arange(m, 0, -1) * sds
    u = u / np.sqrt(u @ u)
    L = np.tril(np.ones((m, m))) * sds
    root = L - np.outer(L @ u, u)
    C = root @ root.T
    if construction == "pca":
        values, vectors = np.linalg.eigh(C)
        B = (vectors * np.sqrt(np.maximum(values, 0)))[:, :0:-1]
    else:
        # Column c of the unconditional construction is new at the c-th fixing of the order.
        support = np.abs(brownian_matrix(times, construction)) > 0
        order = np.argsort(m - 1 - np.argmax(support[:, ::-1], axis=1))
        kept = order[:-1]
        B = np.zeros((m, m - 1))
        B[kept] = np.linalg.cholesky(C[np.ix_(kept, kept)])
        B[order[-1]] = -B[kept].sum(axis=0)
    return np.diff(B, axis=0, prepend=0.0) / sds[:, None]


def widen(z, count, scale):
    """Scale the first ``count`` rows of standard normals; also return the likelihood ratios."""
    z = z.copy()
    z[:count] *= scale
    exponent = 0.5 * (1 - 1 / scale**2) * np.sum(z[:count]**2, axis=0)
    return z, scale**min(count, len(z)) * np.exp(-exponent)


def _integrals(spot, strikes, means, sds, normals, factor, backend, diagnostics):
    prices, errors = [], []
    for strike in strikes:
        args = spot, strike, means, sds, normals
        values = smoothed_remainder(*args, backend=backend)
        prices.append(factor*values)
        if diagnostics:
            errors.append(factor*abs(values-cdf_remainder(*args)))
    return prices+errors


def gbm_remainder(model, times, strikes, construction="pca", widened=WIDENED, scale=SCALE, *,
                  backend="auto", diagnostics=False):
    """Dimension m - 1 and the function from normals (paths, m - 1) to one array per strike.

    Each array estimates the discounted conditional remainder by numerical integration.
    Diagnostics append one absolute integration discrepancy per strike.
    """
    choice = "native" if native.use_native(backend) else "numpy"
    strikes = tuple(strikes)
    _check_gbm_band(model, times, strikes)
    gaps = np.diff(times, prepend=0.0)
    sds = model.volatility * np.sqrt(gaps)
    means = (model.rate - model.dividend - 0.5 * model.volatility**2) * gaps
    Q = complement_matrix(times, sds, construction)
    discount = math.exp(-model.rate * times[-1])

    def integrand(z):
        y, weight = widen(z.T, widened, scale)
        shape = (len(gaps), len(z))
        moments = np.broadcast_to(means[:, None], shape), np.broadcast_to(sds[:, None], shape)
        return _integrals(model.spot, strikes, *moments, Q @ y, discount*weight, choice, diagnostics)

    return len(gaps) - 1, integrand


def interleave(n_variance, n_returns, order):
    """Sobol' coordinates given to the variance normals and to the return normals."""
    if order == "variance first":
        return np.arange(n_variance), n_variance + np.arange(n_returns)
    if order == "returns first":
        return n_returns + np.arange(n_variance), np.arange(n_returns)
    if order != "interleaved":
        raise ValueError("Order must be variance first, returns first or interleaved.")
    # One of each while both last, starting with the variance.
    rank = np.concatenate((2 * np.arange(n_variance), 2 * np.arange(n_returns) + 1))
    position = np.argsort(np.argsort(rank))
    return position[:n_variance], position[n_variance:]


def heston_remainder(model, times, strikes, *, steps=1, moments=None, order="interleaved",
                     variance_construction="pca", return_construction="pca",
                     widened=WIDENED, scale=SCALE, backend="auto", diagnostics=False):
    """As gbm_remainder, for Heston: m * steps variance normals and m - 1 return normals.

    The direction u depends on the variance path, so each path has its own reflection. The
    variance normals are the scaled increments of a Brownian motion built by
    ``variance_construction``. ``return_construction`` rotates y so that a path with constant
    variance would follow it exactly. "increments" for the variance and None for the returns
    leave the coordinates as they are. ``moments`` maps variance normals (m, steps, paths) to the
    conditional means and standard deviations of the log-returns; the default is the qe scheme.
    """
    compiled = native.use_native(backend)
    choice = "native" if compiled else "numpy"
    m = len(times)
    gaps = np.diff(times, prepend=0.0)
    fine = np.repeat(gaps / steps, steps)
    P = np.diff(brownian_matrix(np.cumsum(fine), variance_construction), axis=0, prepend=0.0)
    P /= np.sqrt(fine)[:, None]
    root = np.sqrt(gaps)
    u = np.arange(m, 0, -1) * root
    R = np.eye(m - 1)
    if return_construction is not None:
        # H Q has a zero first row, so reflect(u, R y) = Q y.
        v = u / np.sqrt(u @ u) + np.eye(m)[0]
        Q = complement_matrix(times, root, return_construction)
        R = (Q - np.outer(v, v @ Q) / v[0])[1:]
    for_variance, for_returns = interleave(m * steps, m - 1, order)
    weights = np.arange(m, 0, -1)[:, None]
    discount = math.exp(-model.rate * times[-1])
    if moments is None:
        if compiled:
            moments = lambda normals: native.qe_moments(model, times, normals)
        else:
            def moments(normals):
                pairs = return_moments(model, times, (steps,), normals.shape[2], None, "qe", normals)
                return [np.array(x)[:, 0] for x in zip(*pairs)]

    def integrand(z):
        y, ratio = widen(z[:, for_returns].T, widened, scale)
        means, sds = moments((P @ z[:, for_variance].T).reshape(m, steps, len(z)))
        direction = weights * sds
        length = np.sqrt(np.sum(direction**2, axis=0))
        # Without variance there is no direction and the normals are multiplied by zero anyway.
        normals = reflect(direction / np.where(length > 0, length, 1), R @ y)
        return _integrals(model.spot, strikes, means, sds, normals, discount*ratio, choice, diagnostics)

    return m * steps + m - 1, integrand


def price_asian_smooth_rqmc(model, contract, n_points, n_randomisations, seed, *, steps=1,
                            confidence=0.95, block_size=4096, backend="auto", diagnostics=False):
    """Arithmetic Asian put: the exactly known part plus RQMC on the smoothed remainder.

    The conditional integral uses six nodes and can bias either model on wide bands.
    GBM paths are exact. Under Heston the remainder also has the time-stepping
    bias of the qe scheme with ``steps`` steps per fixing interval. One
    independent observation is one randomisation, as in qmc.price_asian_rqmc. Nothing is fitted;
    WIDENED, SCALE and the orderings were fixed on pilot runs. diagnostics=True
    adds the weighted mean absolute path discrepancy from CDF integration.
    """
    choice = "native" if native.use_native(backend) else "numpy"
    times, strikes = contract.fixing_times, (contract.strike,)
    if len(times) < 2:
        raise ValueError("With one fixing the arithmetic and geometric averages are the same.")
    _validate_int(steps, "Step count", 1)
    if isinstance(model, GBM):
        known = gbm_known_part(model, contract)
        dimension, integrand = gbm_remainder(model, times, strikes, backend=choice, diagnostics=diagnostics)
    else:
        known = heston_known_part(model, contract, backend=choice)
        dimension, integrand = heston_remainder(model, times, strikes, steps=steps, backend=choice,
                                               diagnostics=diagnostics)
    values = randomised_means(integrand, dimension, n_points, n_randomisations, seed, block_size)
    result = _estimate(known + values[0], n_points, len(times), confidence)
    return replace(result, numerical_error=float(values[1].mean())) if diagnostics else result
