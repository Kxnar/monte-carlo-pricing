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
    refinement: float     # change in price when the step is halved and the range extended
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


def _invert(model, contract, h, tail):
    """E[min(G, K)] by the trapezoidal rule on Lewis's integral.

    E[min(G, K)] = sqrt(S_0 K) / pi
                   * integral_0^inf Re[exp(-i u k) phi(u - i/2)] / (u^2 + 1/4) du,

    with k = log(K / S_0) and phi(w) = E[(G / S_0)^(i w)]. The integrand is
    analytic in a strip of half-width 1/2, so the error falls like exp(-pi / h).
    """
    k = math.log(contract.strike/model.spot)
    front = math.sqrt(model.spot*contract.strike)/math.pi
    total = slope = 0.0
    block, start, peak = 512, 0, 0.0
    while True:
        u = h*np.arange(start, start+block)
        phi = log_geometric_transform(model, contract.fixing_times, 0.5+1j*u)
        values = np.exp(-1j*u*k)*phi/(u*u+0.25)
        weights = np.full(block, h)
        if start == 0:
            weights[0] = 0.5*h
        total += float(np.dot(weights, values.real))
        # d/dS_0 of S_0^(1/2 + iu), at fixed strike.
        slope += float(np.dot(weights, ((0.5+1j*u)*values).real))
        size = np.abs(values)*np.maximum(1, u)
        peak = max(peak, float(size.max()))
        start += block
        if size[-32:].max() < tail*peak:
            return front*total, front*slope/model.spot, start
        if start > 2**20:
            raise ArithmeticError("The Fourier integral did not decay; the maturity may be too short.")


def heston_geometric_put(model, contract, *, h=0.08, tail=1e-16):
    """Discounted put on the discretely monitored geometric average.

    ``contract`` is a gbm.AsianPut. A contract with one fixing is a European put.
    """
    discount = math.exp(-model.rate*contract.maturity)
    capped, slope, _ = _invert(model, contract, h, tail)
    finer, finer_slope, count = _invert(model, contract, 0.5*h, 0.01*tail)
    return TransformPrice(discount*(contract.strike-finer), -discount*finer_slope,
                          discount*abs(finer-capped), count)
