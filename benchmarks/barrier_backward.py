"""Independent price-only recursion for equally spaced discrete barriers."""

import math
import numpy as np


def backward_check(model, put, points_per_sd, bump):
    """Simpson integration on a uniform log grid, then five spot valuations.

    Work backwards from the terminal payoff. Use no barrier library functions,
    CDFs, scores or derivatives. The public reference uses a forward density
    recursion, composite Gauss-Legendre integration and an analytic final step.
    """
    m = len(put.monitoring_times)
    dt = put.maturity / m
    if not np.allclose(np.diff(put.monitoring_times, prepend=0.), dt, atol=0., rtol=1e-12):
        raise ValueError("Backward check requires equal time steps")
    s = model.volatility * math.sqrt(dt)
    drift = (model.rate - model.dividend - model.volatility**2 / 2) * dt
    # Use log(S/B). Both barrier and strike must be panel boundaries so
    # no Simpson panel straddles the payoff kink. Use the right limit at B.
    strike = math.log(put.strike / put.barrier)
    dx = strike / (2 * math.ceil(.5 * points_per_sd * strike / s))
    spots = model.spot + np.arange(-2, 3) * bump
    starts = np.log(spots / put.barrier)
    top = max(strike, starts[-1] + max(0., m * drift) + 10 * math.sqrt(m) * s)
    x = dx * np.arange(2 * math.ceil(.5 * top / dx) + 1)
    weights = np.ones_like(x)
    weights[1::2] = 4
    weights[2:-1:2] = 2
    weights *= dx / 3
    value = np.maximum(put.strike - put.barrier * np.exp(x), 0.)

    def density(move):
        return np.exp(-.5 * ((move - drift) / s)**2) / (s * math.sqrt(2 * math.pi))

    # For each starting x_i sum over y_j with density(y_j - x_i).
    # Zero padding prevents the tails from wrapping to the other boundary.
    radius = math.ceil((10 * s + abs(drift)) / dx)
    kernel = density(-dx * np.arange(-radius, radius + 1))
    length = 1 << (len(x) + len(kernel) - 2).bit_length()
    transform = np.fft.rfft(kernel, length)
    for _ in range(m - 1):
        padded = np.fft.irfft(transform * np.fft.rfft(value * weights, length), length)
        value = padded[radius:radius + len(x)]
    prices = density(x - starts[:, None]) @ (value * weights)
    a, b, c, d, e = prices * math.exp(-model.rate * put.maturity)
    delta = (a - 8*b + 8*d - e) / (12 * bump)
    gamma = (-a + 16*b - 30*c + 16*d - e) / (12 * bump**2)
    return np.array([c, delta, gamma])
