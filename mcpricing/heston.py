"""Heston model: semi-analytic European and discrete geometric Asian puts.

    dS / S = (r - q) dt + sqrt(v) dW_1
    dv     = kappa (theta - v) dt + xi sqrt(v) dW_2,    d<W_1, W_2> = rho dt

The variance is affine, so for complex a and b with bounded moments

    E[exp(a (x_T - x_t) + b v_T) | v_t] = exp(A(tau; a, b) + D(tau; a, b) v_t),

where x = log S and, with beta = kappa - rho xi a,

    D' = xi^2 D^2 / 2 - beta D + (a^2 - a) / 2,    D(0) = b,
    A' = (r - q) a + kappa theta D,                A(0) = 0.

The log of a geometric average is a weighted sum of x at the fixings. Working
backwards from the last fixing and using the end value of D on one interval as
the start value on the previous one gives its transform exactly, with no time
stepping (Kim and Wee, 2014). One fixing is the European put.

This expectation is that of the continuous-time model. A simulated geometric
average carries time-discretisation error, and the two should not be confused.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Heston:
    spot: float = 100.0
    rate: float = 0.03
    dividend: float = 0.0
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.3
    rho: float = -0.7

    def __post_init__(self):
        values = (self.spot, self.rate, self.dividend, self.v0, self.kappa, self.theta, self.xi, self.rho)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("Heston parameters must be finite.")
        if min(self.spot, self.kappa, self.theta, self.xi) <= 0 or self.v0 < 0:
            raise ValueError("Spot, kappa, theta and xi must be positive and v0 nonnegative.")
        if not -1 < self.rho < 1:
            raise ValueError("Correlation must be strictly between -1 and 1.")

    @property
    def feller_ratio(self):
        """2 kappa theta / xi^2: the variance can reach zero when this is below one."""
        return 2*self.kappa*self.theta/self.xi**2


@dataclass(frozen=True)
class TransformPrice:
    price: float
    delta: float
    refinement: float     # change in the price when the step was last halved
    evaluations: int


def _riccati(model, a, b, tau):
    """A and D after time tau. b is the terminal coefficient of the variance.

    The solution contains log R(tau) with R(s) = (1 - g e^{-ds}) / (1 - g), and
    the right branch is the one continuous in s from R(0) = 1. Two cases are safe:
    if |g| < 1, both factors stay in the right half-plane, so the difference of
    principal logs is continuous; if |g d tau| <= |1 - g| / 2, then |R - 1| <= 1/2
    throughout, because |1 - e^{-w}| <= |w| for Re w >= 0. Otherwise the interval
    is halved, which the flow property of the equation allows.
    """
    beta = model.kappa-model.rho*model.xi*a
    d = np.sqrt(beta*beta-model.xi**2*(a*a-a))       # principal root, Re d >= 0
    low, high = (beta-d)/model.xi**2, (beta+d)/model.xi**2
    g = (b-low)/(b-high)
    inside = np.abs(g) < 1
    if not np.all(inside | (2*np.abs(g*d)*tau <= np.abs(1-g))):
        first, middle = _riccati(model, a, b, 0.5*tau)
        second, D = _riccati(model, a, middle, 0.5*tau)
        return first+second, D
    decay = np.exp(-d*tau)
    D = (low-high*g*decay)/(1-g*decay)
    safe = np.where(inside, g, 0)
    log_ratio = np.where(inside, np.log1p(-safe*decay)-np.log1p(-safe),
                         np.log1p(np.where(inside, 0, g*(1-decay)/(1-g))))
    integral = low*tau-2/model.xi**2*log_ratio
    return (model.rate-model.dividend)*a*tau+model.kappa*model.theta*integral, D

def log_geometric_transform(model, fixing_times, z):
    """E[(G / S_0)^z] for the geometric average G over the fixing times."""
    z = np.asarray(z, dtype=complex)
    gaps = np.diff(fixing_times, prepend=0.0)
    m = len(gaps)
    A, D = np.zeros_like(z), np.zeros_like(z)
    for k in range(m-1, -1, -1):
        # On interval k the return enters every later fixing: weight (m - k) / m.
        step, D = _riccati(model, z*(m-k)/m, D, gaps[k])
        A = A+step
    return np.exp(A+D*model.v0)


def half_line(f, tolerance, scale=0.5):
    """Integral over u > 0 of the real part of each row of f(u), an even function of u.

    Substituting u = scale sinh(t) turns exponential decay in u into double exponential
    decay in t, so a few dozen points cover the range that would take thousands in u.
    The integrand stays analytic in a strip around the real t axis, where the
    trapezoidal rule errs by exp(-c / step): halving the step about squares the error.
    Halving stops when no row moves by more than ``tolerance``; what is then left is of
    the order of its square. Returns the integrals, the last move and the number of points.
    """
    terms = lambda t: (f(scale*np.sinh(t))*(scale*np.cosh(t))).real
    step, values = 1.0, terms(np.arange(18.0))              # sinh(17) = 1.2e7
    size = np.abs(values)
    end = int(np.nonzero(np.any(size > 1e-18*size.max(axis=1, keepdims=True), axis=0))[0][-1])+1
    if end > 17:
        raise ArithmeticError("The Fourier integral does not decay; the maturity may be too short.")
    total, points = values.sum(axis=1)-0.5*values[:, 0], 18
    while points < 2**15:
        step /= 2
        t = np.arange(step, end, 2*step)
        finer = total+terms(t).sum(axis=1)
        moved = float(np.abs(step*finer-2*step*total).max())
        total, points = finer, points+len(t)
        if step <= 0.25 and moved <= tolerance:
            return step*total, moved, points
    raise ArithmeticError("The Fourier integral did not converge.")


def heston_geometric_put(model, contract, *, tolerance=1e-9):
    """Discounted put on the discretely monitored geometric average.

    ``contract`` is a gbm.AsianPut. A contract with one fixing is a European put.
    With k = log(K / S_0) and phi(w) = E[(G / S_0)^(i w)], Lewis's integral gives

    E[min(G, K)] = sqrt(S_0 K) / pi
                   * integral_0^inf Re[exp(-i u k) phi(u - i/2)] / (u^2 + 1/4) du.

    ``tolerance`` is relative to the spot; see half_line.
    """
    k = math.log(contract.strike/model.spot)
    front = math.sqrt(model.spot*contract.strike)/math.pi

    def integrand(u):
        z = 0.5+1j*u
        values = front*np.exp(-1j*u*k)*log_geometric_transform(model, contract.fixing_times, z)/(u*u+0.25)
        return np.stack((values, z*values))                 # the second is S_0 d/dS_0, strike fixed

    (capped, slope), moved, points = half_line(integrand, tolerance*model.spot)
    discount = math.exp(-model.rate*contract.maturity)
    return TransformPrice(discount*(contract.strike-float(capped)), -discount*float(slope)/model.spot,
                          discount*moved, points)
