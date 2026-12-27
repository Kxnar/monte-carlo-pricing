"""Repeated float64 Black-Scholes Asian put prices with fixed contract setup.

By default the prepared callable returns a price only. For a geometric control, first
fit its coefficient on an independent seed with fit=True. A scrambled
Sobol price averages four sets. The regression uses 32 independent sets of
the same size because the optimal slope depends on the size of the net.
"""
import math

import numpy as np

from .asian import _Moments, geometric_put
from .conditional_cdf import cdf_remainder
from .conditioning import _check_gbm_band, NODES, WEIGHTS, SplitEstimate, gbm_known_part, smoothed_remainder
from .gbm import GBM
from .qmc import (_scramble, _sobol_rows, _validate_int, brownian_matrix,
                  norm_ppf, sobol_direction_numbers)
from .smooth_qmc import SCALE, WIDENED, complement_matrix, widen

BLOCK = 4096
METHODS = ("MC", "split", "Sobol", "Sobol split", "Rotated split")


def _conditional(spot, strike, drift, sd):
    """Specialise conditioning._band to moments common to every GBM path."""
    m = len(sd)
    weights = (np.arange(m, 0, -1)/m)[:, None]
    shift = math.log(spot/strike)
    length = np.sqrt(np.sum((weights*sd)**2))
    centre = np.sum(weights*drift)+shift
    if abs(centre) > 38*length:
        def tail(z):
            return smoothed_remainder(spot, strike, np.broadcast_to(drift, z.shape),
                                      np.broadcast_to(sd, z.shape), z, backend="numpy")
        return tail
    direction = weights*sd/length
    beta = np.cumsum(sd*direction, axis=0)
    top = -centre/length
    nodes = (1+NODES)[:, None]
    scale = strike/math.sqrt(2*math.pi)

    def remainder(z):
        residual = z-direction*(direction.T @ z)
        alpha = np.cumsum(drift+sd*residual, axis=0)+shift
        low = np.full(z.shape[1], top)
        for _ in range(50):
            stocks = np.exp(alpha+beta*low)
            average = stocks.sum(axis=0)/m
            low -= np.log(average)*average/((beta*stocks).sum(axis=0)/m)
            if average.max() < 1+1e-7:
                break
        else:
            raise ArithmeticError("Newton's method for the edge of the band did not converge.")
        half = .5*(top-low)
        # Fuse the six small reductions. Keep larger work arrays block-sized.
        if alpha.size <= BLOCK:
            x = low+half*nodes
            gap = np.exp(alpha[:, None, :]+beta[:, None, :]*x).sum(axis=0)/m-1
            total = WEIGHTS @ (gap*np.exp(-.5*x*x))
        else:
            total = 0.
            for node, weight in zip(NODES, WEIGHTS):
                x = low+half*(1+node)
                total += weight*(np.exp(alpha+beta*x).sum(axis=0)/m-1)*np.exp(-.5*x*x)
        return scale*half*total

    return remainder


def _sobol(dimension):
    """As qmc.randomised_means, batching small nets before the inverse CDF."""
    directions = sobol_direction_numbers(dimension, reversed_bits=True)
    base = _sobol_rows(directions, BLOCK)

    def means(integrand, points, sets, seed):
        children = np.random.SeedSequence(seed).spawn(sets)
        generators = [np.random.default_rng(child) for child in children]
        keys = [rng.integers(0, 1 << 32, (1, dimension), dtype=np.uint32) for rng in generators]
        total = 0.
        for start in range(0, points, BLOCK):
            block = base[:min(points-start, BLOCK)]
            if start:
                block = block ^ _sobol_rows(directions, 1, start)
            # Each child still draws the same jitter in the same order.
            batch = max(1, BLOCK//len(block))
            parts = []
            for first in range(0, sets, batch):
                group = range(first, min(first+batch, sets))
                u = [_scramble(block, keys[i], generators[i]) for i in group]
                z = norm_ppf(u[0] if len(u) == 1 else np.concatenate(u))
                values = integrand(z.T)
                parts.append([v.reshape(len(group), -1).sum(axis=1) for v in values])
            total = total + np.concatenate(parts, axis=1)
        return total/points

    return means


def prepare(model, put, method, *, diagnostics=False):
    """Return price(paths, seed, slope=None, *, fit=False) for one fixed contract.

    Methods MC and Sobol use fitted geometric controls. The two full-path
    splits are 'split' and 'Sobol split'. 'Rotated split' uses the package
    conditional PCA and wider normal tails from smooth_qmc.

    With diagnostics=True, split methods return a SplitEstimate. Its sampling
    SE uses independent paths or four independent set means. numerical_error
    is the mean absolute weighted path difference from CDF integration.
    """
    if not isinstance(model, GBM) or len(put.fixing_times) < 2:
        raise ValueError("Use GBM with at least two fixings.")
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}.")
    split, rotated = method.endswith("split"), method == "Rotated split"
    if diagnostics and not split:
        raise ValueError("Integration diagnostics require a split method.")
    times, strike, spot = put.fixing_times, put.strike, model.spot
    m = len(times)
    dt = np.diff(times, prepend=0.)[:, None]
    sd = model.volatility*np.sqrt(dt)
    drift = (model.rate-model.dividend-.5*model.volatility**2)*dt
    discount = math.exp(-model.rate*put.maturity)
    known = gbm_known_part(model, put) if split else geometric_put(model, put)
    if split:
        _check_gbm_band(model, times, (strike,))
        remainder = _conditional(spot, strike, drift, sd)
    sobol = method.startswith("Sobol") or rotated
    if sobol:
        means = _sobol(m-1 if rotated else m)
        if rotated:
            rotation = complement_matrix(times, sd[:, 0], "pca")
        else:
            rotation = np.diff(brownian_matrix(times, "pca"), axis=0, prepend=0.)/np.sqrt(dt)

    def integrand(z):
        factor = discount
        if rotated:
            z, weight = widen(z, WIDENED, SCALE)
            factor = discount*weight
        if sobol:
            z = rotation @ z
        if split:
            values = remainder(z)
            if diagnostics:
                check = cdf_remainder(spot, strike, np.broadcast_to(drift, z.shape),
                                      np.broadcast_to(sd, z.shape), z)
                return factor*values, factor*abs(values-check)
            return (factor*values,)
        logs = np.cumsum(drift+sd*z, axis=0)
        a = spot*np.exp(logs).mean(axis=0)
        g = spot*np.exp(logs.mean(axis=0))
        return discount*np.maximum(strike-a, 0), discount*np.maximum(strike-g, 0)

    def price(paths, seed, slope=None, *, fit=False):
        _validate_int(paths, "Paths", 2 if fit or diagnostics else 1)
        if fit and split:
            raise ValueError("Only a control has a slope.")
        if not split and not fit and (slope is None or not math.isfinite(slope)):
            raise ValueError("Supply an independently fitted finite slope.")
        if sobol:
            if paths % 4:
                raise ValueError("Use four equally sized sets.")
            samples = means(integrand, paths//4, 32 if fit else 4, seed)
        else:
            rng = np.random.default_rng(seed)
            blocks = []
            if diagnostics:
                moments = _Moments()
            for start in range(0, paths, BLOCK):
                block = integrand(rng.standard_normal((m, min(BLOCK, paths-start))))
                if diagnostics:
                    moments.update(block[0])
                blocks.append(block if fit else [v.sum() for v in block])
            samples = np.concatenate(blocks, axis=1) if fit else np.sum(blocks, axis=0)/paths
        if fit:
            covariance, variance = np.cov(samples)[:, 1]
            return float(covariance/variance) if variance > 0 else 0.
        if split:
            value = float(known+np.mean(samples[0]))
            if diagnostics:
                se = samples[0].std(ddof=1)/2 if sobol else math.sqrt(moments.covariance[0, 0]/paths)
                return SplitEstimate(value, float(se), known, paths, float(np.mean(samples[1])))
            return value
        return float(np.mean(samples[0]-slope*(samples[1]-known)))

    return price
