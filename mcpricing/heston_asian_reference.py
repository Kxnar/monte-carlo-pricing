"""Deterministic reference for the discrete arithmetic Asian put under Heston.

As in ``convolution.py`` the average nests: with X_k the log-return between
fixings, m A / S_0 = e^{L_1}, L_m = X_m and L_k = X_k + log(1 + e^{L_{k+1}}).
Returns now depend on each other through the variance, so the recursion carries
the variance v at the start of each interval as a second variable. Let F_k(z; v)
be E[e^{z L_k} | v_{k-1} = v]. The variance is Markov, hence

    F_k(z; v) = integral psi_k(z; v, w) H_{k+1}(z; w) dw,
    H_{k+1}(z; w) = integral e^{z log(1 + e^u)} f_{k+1}(u; w) du,

where f_{k+1} is the density with transform F_{k+1} and psi is the transform of
the return restricted to the variance ending at w:

    psi(z; v, w) dw = E[e^{z X}; v_tau in dw | v_0 = v].

psi is known in closed form. Given the variance path, X is normal with mean and
variance linear in the integrated variance; a change of measure that replaces
kappa by gamma = sqrt((kappa - rho xi z)^2 - xi^2 (z^2 - z)) absorbs the
integrated variance, leaving the square-root transition density with a complex
mean-reversion speed (the argument behind Broadie and Kaya, 2006).

The density behaves like w^nu near zero, nu = 2 kappa theta / xi^2 - 1, which is
unbounded when the variance can reach zero. Gauss-Jacobi nodes in sqrt(w) carry
that factor exactly. The put follows from F_1 by the same Fourier integral as in
``heston.py``: there the spot enters as S_0^z with z = 1/2 + iy, so each derivative
in log S_0 is a factor z. Needs SciPy (Bessel functions, Jacobi nodes).
"""
from dataclasses import dataclass
import math
import numpy as np

from .gbm import validate_times
from .heston import _riccati


TOLERANCE = 1e-7            # in the two quantities below that are known exactly


@dataclass(frozen=True)
class HestonAsianReference:
    strikes: tuple
    prices: tuple
    deltas: tuple
    gammas: tuple
    mass_error: float         # |E[1] - 1| after the whole recursion
    forward_error: float      # relative error in E[average], known exactly
    settings: dict


def _partial_transform(model, z, v, w, tau):
    """psi(z; v, w) / w^nu for all z (rows), v and w (last two axes)."""
    from scipy.special import gammaln, ive
    z = np.asarray(z, dtype=complex)[:, None, None]
    v, w = v[None, :, None], w[None, None, :]
    xi2, b = model.xi**2, model.kappa*model.theta
    nu = 2*b/xi2-1
    gamma = np.sqrt((model.kappa-model.rho*model.xi*z)**2-xi2*(z*z-z))
    decay = np.exp(-gamma*tau)
    # gamma and 1 - decay both lie in the right half-plane: logs stay continuous.
    log_c = np.log(2*gamma/xi2)-np.log1p(-decay)
    c = np.exp(log_c)
    x = 2*c*np.sqrt(v*w)*np.exp(-0.5*gamma*tau)
    x = np.where(x.real < 0, -x, x)                  # I_nu(x) / x^nu is even
    small = np.abs(x) < 1e-6
    safe = np.where(small, 1, x)
    log_bessel = np.where(small, -gammaln(nu+1),
                          np.log(ive(nu, safe))+np.abs(safe.real)-nu*np.log(0.5*safe))
    exponent = ((model.rate-model.dividend)*z*tau
                + (z*model.rho/model.xi+(gamma-model.kappa)/xi2)*(w-v-b*tau)
                + (nu+1)*log_c-c*(v*decay+w)+log_bessel)
    return np.exp(exponent)


def _taper(x):
    """Infinitely smooth step: 1 up to x = 1/2, 0 from x = 1."""
    x = np.clip(2*np.asarray(x)-1, 1e-3, 1-1e-3)
    return 1/(1+np.exp(np.clip(1/(1-x)-1/x, -700, 700)))


def _variance_range(model, t=32.0):
    """A level the variance exceeds with probability below exp(-t) at any one date.

    The variance is a scaled non-central chi-square. Its mean stays below
    max(v0, theta) and its own variance below (v0/2 + theta) xi^2 / (2 kappa),
    and P(X > mean + sqrt(2 t var) + t scale) <= exp(-t) with scale =
    xi^2 / (2 kappa) (Birge, 2001, lemma 8.1). The square root matters when
    2 kappa theta / xi^2 is large and the law is nearly normal.
    """
    scale = model.xi**2/(2*model.kappa)
    return max(model.v0, model.theta)+math.sqrt(2*t*(model.v0/2+model.theta)*scale)+t*scale


def heston_asian_put_references(model, fixing_times, strikes, *, half_range=3.0, frequency=800.0,
                                variance_nodes=48, variance_max=None, h=0.1, chunk=128):
    """Puts on the arithmetic average, one per strike, paid at the last fixing.

    The recursion does not involve the strike, so extra strikes are nearly free.
    ``half_range``: L_k is kept within this distance of log(m - k + 1).
    ``frequency``: cut-off of the Fourier integrals in L; the grid step in L is
    pi / frequency. ``variance_nodes``, ``variance_max``: quadrature in variance.
    Judge a result by changing each one, not by the diagnostics alone. A run
    that misses the total probability or the forward by more than ``TOLERANCE``
    is refused. Daily fixings end that way: the variance moves so little in a
    day that a fixed set of nodes cannot follow it.
    """
    from scipy.special import roots_jacobi
    times = validate_times(fixing_times)
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    if m < 2:
        raise ValueError("Use heston_geometric_put for a single fixing.")
    nu = model.feller_ratio-1
    if variance_max is None:
        variance_max = _variance_range(model)
    # w = y^2, w^nu dw = 2 y^(2 nu + 1) dy on [0, y_max].
    power = 2*nu+1
    nodes, weights = roots_jacobi(variance_nodes, 0, power)
    half = 0.5*math.sqrt(variance_max)
    variances = (half*(nodes+1))**2
    weights = 2*weights*half**(power+1)

    ds = math.pi/half_range                          # period 2 half_range in L
    s = ds*np.arange(math.ceil(frequency/ds)+1)
    du = math.pi/frequency
    offsets = du*np.arange(-math.floor(half_range/du), math.floor(half_range/du)+1)
    kept, keep = {}, len(s)*variance_nodes**2*16 < 100e6     # reuse between equal gaps

    def between_nodes(start, z, tau):
        key = (start, round(tau, 12))
        if key in kept:
            return kept[key]
        psi = _partial_transform(model, z, variances, variances, tau)
        if keep:
            kept[key] = psi
        return psi

    def later_transform(z, density, u):
        """H(z; w) for each z and node: the trapezoidal rule in u."""
        phase = np.exp(np.multiply.outer(z, np.logaddexp(0.0, u)))
        return du*(phase @ density)

    density = u = None
    for k in range(m-1, 0, -1):
        new_u = math.log(m-k)+offsets
        new = np.zeros((len(new_u), variance_nodes))
        for start in range(0, len(s), chunk):
            part = s[start:start+chunk]
            z = 1j*part
            if k == m-1:
                A, D = _riccati(model, z, np.zeros_like(z), gaps[k])
                F = np.exp(A[:, None]+D[:, None]*variances)
            else:
                H = later_transform(z, density, u)*weights
                F = (between_nodes(start, z, gaps[k]) @ H[:, :, None])[:, :, 0]
            # Cutting the inverse transform sharply makes the density ring, and
            # the ringing is cut again at the ends of the grid in u. The factor
            # exp(z log(1 + e^u)) is smooth, so it does not see frequencies far
            # above |z|: fading them out loses nothing and removes the ringing.
            step = ds/math.pi*_taper(part/frequency)
            if start == 0:
                step[0] *= 0.5
            phase = np.exp(-1j*np.multiply.outer(new_u, part))*step
            new += phase.real @ F.real-phase.imag @ F.imag
        density, u = new, new_u

    start_variance = np.array([model.v0])

    def first_transform(z):
        psi = _partial_transform(model, z, start_variance, variances, gaps[0])[:, 0, :]
        return np.sum(psi*weights*later_transform(z, density, u), axis=1)

    scale = model.spot/m
    strikes = np.asarray(strikes, dtype=float)
    k = np.log(strikes/scale)
    capped, start = np.zeros((3, len(strikes))), 0       # E[min(m A, K)] and its derivatives in log S_0
    while start*h < frequency:
        y = h*np.arange(start, start+chunk)
        z = 0.5+1j*y
        values = h*first_transform(z)/(y*y+0.25)*z**np.arange(3)[:, None]
        if start == 0:
            values[:, 0] *= 0.5
        capped += (values @ np.exp(-1j*np.multiply.outer(y, k))).real
        start += chunk
        if np.abs(values).max() < 1e-16*h:
            break
    capped *= np.sqrt(scale*strikes)/math.pi

    mass, forward = first_transform(np.array([0.0, 1.0])).real
    carry = model.rate-model.dividend
    exact_forward = float(np.sum(np.exp(carry*times)))
    mass_error, forward_error = abs(float(mass)-1), abs(float(forward)/exact_forward-1)
    if not max(mass_error, forward_error) < TOLERANCE:
        raise ArithmeticError(
            f"The recursion misses the total probability by {mass_error:.1e} and the forward by "
            f"{forward_error:.1e}. Raise half_range (long maturities), variance_max (positive correlation), "
            "variance_nodes and frequency, or space the fixings out.")
    discount = math.exp(-model.rate*times[-1])
    value, first, second = discount*np.array([strikes-capped[0], -capped[1], -capped[2]])
    return HestonAsianReference(
        strikes=tuple(map(float, strikes)), prices=tuple(map(float, value)),
        deltas=tuple(map(float, first/model.spot)), gammas=tuple(map(float, (second-first)/model.spot**2)),
        mass_error=mass_error, forward_error=forward_error,
        settings=dict(half_range=half_range, frequency=frequency, variance_nodes=variance_nodes,
                      variance_max=variance_max, h=h))
