"""Simulated arithmetic and geometric averages under Heston, on nested time grids.

Given the variance path, the log-price increment over a fixing interval is normal,

    x_T - x_t = (r - q)(T - t) + J - I / 2 + sqrt((1 - rho^2) I) Z,
    I = integral of v ds,    J = rho * integral of sqrt(v) dW_2,

with Z independent of the variance. Every scheme below steps the variance and
returns its own I and J - I / 2; ONE normal Z then completes the interval. Its law
at the fixing dates is the same as with one normal per step, because independent
normals add, but fewer numbers are drawn.

It also makes a better coupling. Grids that share the variance noise and Z differ
only through I and J. With a normal per step, a coarse and a fine log-price would
also differ by the products of the two Brownian motions inside a step (their Levy
area), which is what limits a plain coupling to a variance of order h.

Schemes for the variance, with step h:

euler   Full truncation (Lord, Koekkoek and van Dijk, 2010): v may go negative and
        max(v, 0) is used in drift and diffusion.
qe      Andersen (2008), quadratic-exponential, with his martingale correction, so
        that E[S] is exact for every h. The first two conditional moments of v are
        exact. Both branches are functions of one normal z, so a coarse step can
        reuse the scaled sum of the fine normals. The exponential branch increases
        in z; the quadratic one, a (b + z)^2, decreases for z < -b, and b can be as
        small as 1. That loosens the coupling but does not affect its validity.
exact   v is drawn from its noncentral chi-square law. Only I is approximated, by
        the trapezoidal rule. A coarse grid reuses every second value of v, so its
        variance is still exact and costs nothing.
"""
import math
import numpy as np

from .gbm import validate_times

SCHEMES = ("euler", "qe", "exact")


def upper_normal(x):
    """P(Z > x) with relative error below 1.3e-7 (Press et al., Numerical Recipes, erfcc)."""
    y = np.abs(x)/math.sqrt(2)
    t = 1/(1+0.5*y)
    series = 0.0
    for c in (.17087277, -.82215223, 1.48851587, -1.13520398, .27886807,
              -.18628806, .09678418, .37409196, 1.00002368, -1.26551223):
        series = c+t*series
    tail = 0.5*t*np.exp(-y*y+series)
    return np.where(x >= 0, tail, 1-tail)


def _euler(model, v, h, normals):
    noise, area = np.zeros_like(v), np.zeros_like(v)
    for z in normals:
        positive = np.maximum(v, 0)
        shock = np.sqrt(positive*h)*z
        v = v+model.kappa*(model.theta-positive)*h+model.xi*shock
        noise += shock
        area += positive*h
    return v, model.rho*noise-0.5*area, area


def _qe(model, v, h, normals, switch=1.5):
    k, xi, rho = model.kappa, model.xi, model.rho
    decay = math.exp(-k*h)
    # J - I/2 = c1 v + c2 v_new with the trapezoidal I and the identity
    # xi * integral of sqrt(v) dW_2 = v_new - v - kappa theta h + kappa I.
    c2 = 0.5*h*(rho*k/xi-0.5)+rho/xi
    half_noise = 0.25*h*(1-rho**2)                    # Var(sqrt((1 - rho^2) I) Z) / 2 per unit of v
    moment = c2+half_noise
    drift, area = np.zeros_like(v), np.zeros_like(v)
    for z in normals:
        mean = model.theta+(v-model.theta)*decay
        variance = xi**2*(1-decay)/k*(v*decay+0.5*model.theta*(1-decay))
        psi = variance/mean**2
        new, log_moment = np.empty_like(v), np.empty_like(v)

        q = np.flatnonzero(psi <= switch)             # new = a (b + z)^2
        ratio = 2/psi[q]
        b2 = ratio-1+np.sqrt(ratio*(ratio-1))
        a = mean[q]/(1+b2)
        new[q] = a*(np.sqrt(b2)+z[q])**2
        room = 1-2*moment*a

        e = np.flatnonzero(psi > switch)              # mass p at zero, exponential above
        p = (psi[e]-1)/(psi[e]+1)
        rate = (1-p)/mean[e]
        new[e] = np.maximum(np.log((1-p)/upper_normal(z[e])), 0)/rate
        if np.any(room <= 0) or np.any(rate <= moment):
            raise ValueError("The martingale correction does not exist for this step; use a smaller one.")
        log_moment[q] = moment*a*b2/room-0.5*np.log(room)
        log_moment[e] = np.log(p+(1-p)*rate/(rate-moment))

        drift += c2*new-half_noise*v-log_moment
        area += 0.5*h*(v+new)
        v = new
    return v, drift, area


def exact_variance(model, v, h, steps, rng):
    """v at 0, h, ..., steps h, one row per date."""
    decay = math.exp(-model.kappa*h)
    scale = model.xi**2*(1-decay)/(4*model.kappa)
    degrees = 4*model.kappa*model.theta/model.xi**2
    path = np.empty((steps+1, len(v)))
    path[0] = v
    for i in range(steps):
        path[i+1] = scale*rng.noncentral_chisquare(degrees, path[i]*decay/scale)
    return path


def _trapezoid(model, path, h):
    """J - I/2 and I from exact variances; J by the identity quoted in _qe."""
    area = h*(path[1:-1].sum(axis=0)+0.5*(path[0]+path[-1]))
    tilt = model.rho/model.xi
    J = tilt*(path[-1]-path[0]-model.kappa*(model.theta*h*(len(path)-1)-area))
    return J-0.5*area, area


def return_moments(model, fixing_times, step_counts, n_paths, rng, scheme, normals=None):
    """Yield (mean, sd) of each log-return between fixings, given the variance path.

    Both have shape (len(step_counts), n_paths). Given the whole variance path the
    returns are independent normals with these moments. ``step_counts``: steps per
    fixing interval, finest first, each dividing the one before; all grids are
    driven by the same variance noise. Only one interval is held in memory.

    ``normals``, shape (fixings, finest steps, n_paths), replaces the variance noise of the
    euler and qe schemes, for instance by Sobol' points; ``rng`` is then not used.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"Scheme must be one of {SCHEMES}.")
    counts = tuple(int(n) for n in step_counts)
    if not counts or min(counts) < 1 or any(a <= b or a % b for a, b in zip(counts, counts[1:])):
        raise ValueError("Step counts must be positive, decreasing and nested.")
    times = validate_times(fixing_times)
    finest, levels = counts[0], len(counts)
    v = np.full((levels, n_paths), model.v0)
    advance = {"euler": _euler, "qe": _qe}.get(scheme)
    if normals is not None and (scheme == "exact" or np.shape(normals) != (len(times), finest, n_paths)):
        raise ValueError("Supplied normals need the euler or qe scheme and shape (fixings, steps, paths).")
    for k, gap in enumerate(np.diff(times, prepend=0.0)):
        if scheme == "exact":
            path = exact_variance(model, v[0], gap/finest, finest, rng)
            v[0] = path[-1]
        else:
            noise = rng.standard_normal((finest, n_paths)) if normals is None else normals[k]
        mean, sd = np.empty((levels, n_paths)), np.empty((levels, n_paths))
        for i, n in enumerate(counts):
            stride = finest//n
            if scheme == "exact":
                drift, area = _trapezoid(model, path[::stride], gap/n)
            else:
                grouped = noise if stride == 1 else \
                    noise.reshape(n, stride, n_paths).sum(axis=1)/math.sqrt(stride)
                v[i], drift, area = advance(model, v[i], gap/n, grouped)
            mean[i] = (model.rate-model.dividend)*gap+drift
            sd[i] = np.sqrt((1-model.rho**2)*area)
        yield mean, sd


def simulate_averages(model, fixing_times, step_counts, n_paths, rng, scheme):
    """Averages (A, G) on several grids driven by the same randomness.

    Arguments as in ``return_moments``; both results have shape (len(step_counts),
    n_paths). One row has exactly the law of a simulation on that grid alone.
    """
    x, total, log_total = (np.zeros((len(step_counts), n_paths)) for _ in range(3))
    m = 0
    for mean, sd in return_moments(model, fixing_times, step_counts, n_paths, rng, scheme):
        x += mean+sd*rng.standard_normal(n_paths)
        total += np.exp(x)
        log_total += x
        m += 1
    return model.spot*total/m, model.spot*np.exp(log_total/m)


def steps_per_path(step_counts, scheme):
    """Variance steps per path and fixing interval: the exact scheme's coarse grids are free."""
    return step_counts[0] if scheme == "exact" else sum(step_counts)
