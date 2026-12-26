"""Deterministic prices of basket puts, by routes that share nothing with lognormal_average.py.

Two assets: given the first price the second is lognormal, so the put is a one-dimensional integral
of Black formulas.

Any number n of assets with equal weights, forwards F and volatilities and one correlation rho >= 0:
the log-prices are a common normal plus independent normals, so

    A = F exp(-sigma^2 T / 2) exp(sigma sqrt(rho T) Z) (1/n) sum_i exp(tau e_i),   tau = sigma sqrt((1 - rho) T).

The density of the sum is an n-fold convolution, computed by FFT on an equidistant grid. The
lognormal density and all its derivatives vanish at zero, so the trapezoidal rule converges faster
than any power of the step. The payoff kink never meets the grid: Z is integrated in closed form or,
if rho = 0, the last asset is.
"""
import math
import numpy as np

from .convolution import _cdf


def _black_put(strike, forward, sd):
    """Undiscounted E[(k - F exp(sd Z - sd^2/2))^+], elementwise; zero for k <= 0."""
    strike, forward = np.broadcast_arrays(np.asarray(strike, dtype=float), forward)
    d = np.log(np.where(strike > 0, strike, 1)/forward)/sd
    return np.where(strike > 0, strike*_cdf(d+sd/2)-forward*_cdf(d-sd/2), 0)


def two_asset_put(strike, mean, covariance, weights, *, panels=64, order=16, width=10.0):
    """Undiscounted E[(K - w_1 e^{Y_1} - w_2 e^{Y_2})^+] for normal (Y_1, Y_2)."""
    (a, c), (_, b) = covariance
    sd = math.sqrt(a)
    top = min(width, (math.log(strike/weights[0])-mean[0])/sd)            # w_1 e^{Y_1} = K
    if top <= -width:
        return 0.0
    nodes, node_weights = np.polynomial.legendre.leggauss(order)
    half = (top+width)/(2*panels)
    z = (-width+half*(2*np.arange(panels)[:, None]+1+nodes)).ravel()
    rest = b-c*c/a
    forward = weights[1]*np.exp(mean[1]+c/sd*z+rest/2)
    puts = _black_put(strike-weights[0]*np.exp(mean[0]+sd*z), forward, math.sqrt(rest))
    return float(half*np.dot(np.tile(node_weights, panels), puts*np.exp(-0.5*z*z)))/math.sqrt(2*math.pi)


def equal_correlation_put(strike, n, volatility, correlation, *, forward=100.0, maturity=1.0, points_per_sd=24, width=9.0):
    """Undiscounted put on the average of n >= 2 exchangeable assets, 0 <= correlation < 1."""
    common, tau = volatility*math.sqrt(correlation*maturity), volatility*math.sqrt((1-correlation)*maturity)
    k = n if correlation else n-1                                          # terms in the convolution
    single = math.exp(tau*tau/2)
    # The sum is unlikely to be large because of many terms (Gaussian part) or because of one of them.
    top = k*single+width*math.sqrt(k*math.expm1(tau*tau))*single+math.exp(width*tau)
    step = tau/points_per_sd
    size = 2**math.ceil(math.log2(top/step))
    grid = step*np.arange(1, size)
    density = np.append(0, np.exp(-0.5*(np.log(grid)/tau)**2)/(grid*tau*math.sqrt(2*math.pi)))
    # Zero padding to twice the size keeps the tails from wrapping round.
    law = np.fft.irfft(np.fft.rfft(density*step, 2*size)**k, 2*size)[1:size]
    scale = forward*math.exp(-0.5*volatility**2*maturity)/n
    if correlation:
        puts = _black_put(strike, scale*grid*math.exp(common*common/2), common)
    else:
        puts = scale*_black_put(strike/scale-grid, single, tau)
    return float(np.dot(law, puts))
