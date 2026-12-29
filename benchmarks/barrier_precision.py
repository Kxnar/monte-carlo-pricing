"""Audit selected first-move observations by differentiating a high-precision price."""

import mpmath as mp
import numpy as np

from benchmarks import first_shock as study
from mcpricing.barrier_gamma import paired_observations


def high_precision(model, put, tail):
    # Multiply spot factors at 60 decimal digits to recover an interval in
    # first-date currency units. Differentiate the bounded integral's value
    # numerically in spot, holding the later path fixed.
    with mp.workdps(60):
        rate, div, sigma = map(mp.mpf, (model.rate, model.dividend, model.volatility))
        drift = rate - div - sigma**2 / 2
        k, b = mp.mpf(put.strike), mp.mpf(put.barrier)
        dt = mp.mpf(put.monitoring_times[0])
        s = sigma * mp.sqrt(dt)
        factor, low = mp.mpf(1), b
        for z, a, t in zip(tail, put.monitoring_times[:-1], put.monitoring_times[1:], strict=True):
            length = mp.mpf(t) - mp.mpf(a)
            factor *= mp.exp(drift*length + sigma*mp.sqrt(length)*float(z))
            low = max(low, b / factor)
        high = k / factor
        if high <= low:
            return [0., 0., 0.]

        def price(spot):
            mean = mp.log(spot) + drift*dt
            l = (mp.log(low) - mean) / s
            u = (mp.log(high) - mean) / s
            pay = k * (mp.ncdf(u) - mp.ncdf(l))
            stock = factor * mp.exp(mean + s*s/2) * (mp.ncdf(u-s) - mp.ncdf(l-s))
            return mp.exp(-rate*put.maturity) * (pay - stock)

        return [float(mp.diff(price, mp.mpf(model.spot), j)) for j in range(3)]


def audit():
    errors = []
    for i in range(len(study.GRID)):
        model, put = study.contract(i)
        rng = np.random.Generator(np.random.PCG64(730000 + 64*i))
        z = rng.standard_normal((study.N, len(put.monitoring_times)))
        _, actual = paired_observations(model, put, z)
        # Stress extremes and both sides of the short-interval fallback.
        # An active path can contribute too little to affect the estimate.
        times = np.diff(put.monitoring_times, prepend=0.)
        vol = model.volatility
        drift = model.rate - model.dividend - vol**2/2
        tail = np.cumsum(drift*times[1:] + vol*np.sqrt(times[1:])*z[:, 1:], axis=1)
        recovery = tail[:, -1] - np.minimum(0., tail.min(axis=1))
        width = (np.log(put.strike / put.barrier) - recovery)/(vol*np.sqrt(times[0]))
        selected = set(actual.argmax(axis=1)) | set(actual.argmin(axis=1))
        for threshold in (0., .02):
            for side in (-1, 1):
                distance = side*(width-threshold)
                if np.any(distance > 0):
                    selected.add(np.argmin(np.where(distance > 0, distance, np.inf)))
        for j in sorted(selected):
            ref = high_precision(model, put, z[j, 1:])
            errors.append(abs(actual[:, j] - ref))
    return len(errors), np.max(errors, axis=0)


if __name__ == "__main__":
    n, worst = audit()
    print(f"{n} selected paths at 60 digits, max absolute price, delta, gamma differences: {worst}")
