"""Randomised quasi-Monte Carlo (RQMC) for the arithmetic Asian put, NumPy only.

Sobol' points (Joe and Kuo, 2008, up to 260 dimensions) are randomised by a hash
modelled on nested uniform (Owen) scrambling, mapped to Brownian paths, and averaged. The error bar
comes from repeating the whole point set with independent scrambles.
"""
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
import math
import numpy as np

from .asian import ControlFit, contract_signature, geometric_put, model_signature
from .gbm import summary_from_brownian, validate_times

MAX_SOBOL_DIM = 260
SOBOL_BITS = 32
CONSTRUCTIONS = ("increments", "bridge", "pca")


def _validate_int(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")


def _validate_construction(construction):
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"Construction must be one of {CONSTRUCTIONS}, got {construction!r}.")


# --- Sobol' points -----------------------------------------------------------------------

def _make_reversal_table():
    x = np.arange(1 << 16, dtype=np.uint32)
    return sum(((x >> np.uint32(b)) & np.uint32(1)) << np.uint32(15 - b) for b in range(16))


_REVERSED_16 = _make_reversal_table()


def _reverse_bits(x):
    """Reverse the 32 bits of each uint32."""
    return (_REVERSED_16[x & np.uint32(0xFFFF)] << np.uint32(16)) | _REVERSED_16[x >> np.uint32(16)]


@lru_cache(maxsize=1)
def _joe_kuo_rows():
    """Rows (s, a, m_1..m_s) for dimensions 2 to 260: polynomial degree, its bits, initial numbers."""
    text = resources.files("mcpricing").joinpath("data", "joe_kuo_260.txt").read_text(encoding="utf-8")
    rows = [tuple(map(int, line.split())) for line in text.splitlines() if line and line[0] != "#"]
    if [row[0] for row in rows] != list(range(2, MAX_SOBOL_DIM + 1)) or any(len(r) != 3 + r[1] for r in rows):
        raise ValueError("Malformed Joe-Kuo table.")
    return tuple((row[1], row[2], row[3:]) for row in rows)


@lru_cache(maxsize=32)
def sobol_direction_numbers(dimension, *, reversed_bits=False):
    """Direction numbers, shape (32, dimension), uint32; bit 31 of row k stands for 2^-1.

    With reversed_bits, each number is bit-reversed, so XORing rows gives bit-reversed points.
    """
    _validate_int(dimension, "Dimension", 1)
    if dimension > MAX_SOBOL_DIM:
        raise ValueError(f"Dimension must be at most {MAX_SOBOL_DIM}.")
    V = np.empty((SOBOL_BITS, dimension), dtype=np.uint32)
    V[:, 0] = [1 << (SOBOL_BITS - 1 - k) for k in range(SOBOL_BITS)]
    for j, (s, a, initial) in enumerate(_joe_kuo_rows()[:dimension - 1], start=1):
        v = [m << (SOBOL_BITS - 1 - k) for k, m in enumerate(initial)]
        for k in range(s, SOBOL_BITS):
            new = v[k - s] ^ (v[k - s] >> s)
            for i in range(1, s):
                if (a >> (s - 1 - i)) & 1:
                    new ^= v[k - i]
            v.append(new)
        V[:, j] = v
    if reversed_bits:
        V = _reverse_bits(V)
    V.setflags(write=False)
    return V


def _sobol_rows(V, n, start=0):
    """Points start, ..., start + n - 1 in Gray-code order: XOR of the rows of V picked by the bits."""
    if start + n > 1 << SOBOL_BITS:
        raise ValueError(f"start + n must not exceed 2^{SOBOL_BITS}.")
    index = np.arange(start, start + n, dtype=np.uint32)
    gray = index ^ (index >> np.uint32(1))
    x = np.zeros((n, V.shape[1]), dtype=np.uint32)
    for k in range(int(start + n - 1).bit_length()):
        x[(gray >> np.uint32(k)) & np.uint32(1) == 1] ^= V[k]
    return x


def _scramble(reversed_points, column_seeds, rng):
    """Hash-based nested scrambling (Laine and Karras, 2011; Burley, 2020), then map into (0, 1).

    Adding a seed and x ^= x * c with even c are bijections of the 32-bit integers in which each
    bit is changed only by lower bits. The input is bit-reversed, so each binary digit of the
    point is changed only by more significant digits. That keeps every elementary interval count
    of a Sobol' net. Any fixed point plus a uniform seed is uniform, and bijections keep it so:
    each scrambled point is uniform and the average over a point set is unbiased.

    This is not Owen scrambling in distribution. Owen draws an independent random flip for every
    digit prefix; here all flips of a dimension come from one 32-bit seed. Unbiasedness and
    stratification carry over, Owen's variance theorems do not: benchmarks/rqmc_scramble_check.py
    measures a different variance already for f(u) = u.
    """
    x = reversed_points + column_seeds
    for c in (0x6C50B47C, 0xB82F1E52, 0xC7AFE638, 0x8D22F6E6):
        x ^= x * np.uint32(c)
    # Uniform jitter fills the digits below 2^-32. Its range [2^-21, 1 - 2^-21] keeps u inside
    # [2^-53, 1 - 2^-53] after rounding, never 0 or 1.
    u = rng.random(x.shape)
    u *= 1.0 - 2.0**-20
    u += 2.0**-21
    u += _reverse_bits(x)
    u *= 2.0**-SOBOL_BITS
    return u


def sobol_uint32(n, dimension, *, start=0):
    """Unscrambled Sobol' points as 32-bit integers."""
    _validate_int(n, "Point count", 1)
    _validate_int(start, "Start index", 0)
    return _sobol_rows(sobol_direction_numbers(dimension), n, start)


def sobol_points(n, dimension, *, scramble=True, seed=None, start=0):
    """Sobol' points: in [0, 1) unscrambled, or scrambled and uniform on (0, 1), never 0 or 1."""
    if not scramble:
        return sobol_uint32(n, dimension, start=start) * 2.0**-SOBOL_BITS
    _validate_int(n, "Point count", 1)
    _validate_int(start, "Start index", 0)
    rng = np.random.default_rng(seed)
    points = _sobol_rows(sobol_direction_numbers(dimension, reversed_bits=True), n, start)
    return _scramble(points, rng.integers(0, 1 << 32, size=(1, dimension), dtype=np.uint32), rng)


# --- Inverse normal ----------------------------------------------------------------------

# Wichura (1988), Algorithm AS 241 (PPND16): numerator and denominator, highest power first.
_CENTRAL = ((2.5090809287301226727e3, 3.3430575583588128105e4, 6.7265770927008700853e4,
             4.5921953931549871457e4, 1.3731693765509461125e4, 1.9715909503065514427e3,
             1.3314166789178437745e2, 3.3871328727963666080e0),
            (5.2264952788528545610e3, 2.8729085735721942674e4, 3.9307895800092710610e4,
             2.1213794301586595867e4, 5.3941960214247511077e3, 6.8718700749205790830e2,
             4.2313330701600911252e1, 1.0))
_MIDDLE = ((7.74545014278341407640e-4, 2.27238449892691845833e-2, 2.41780725177450611770e-1,
            1.27045825245236838258e0, 3.64784832476320460504e0, 5.76949722146069140550e0,
            4.63033784615654529590e0, 1.42343711074968357734e0),
           (1.05075007164441684324e-9, 5.47593808499534494600e-4, 1.51986665636164571966e-2,
            1.48103976427480074590e-1, 6.89767334985100004550e-1, 1.67638483018380384940e0,
            2.05319162663775882187e0, 1.0))
_FAR = ((2.01033439929228813265e-7, 2.71155556874348757815e-5, 1.24266094738807843860e-3,
         2.65321895265761230930e-2, 2.96560571828504891230e-1, 1.78482653991729133580e0,
         5.46378491116411436990e0, 6.65790464350110377720e0),
        (2.04426310338993978564e-15, 1.42151175831644588870e-7, 1.84631831751005468180e-5,
         7.86869131145613259100e-4, 1.48753612908506148525e-2, 1.36929880922735805310e-1,
         5.99832206555887937690e-1, 1.0))


def _rational(coefficients, x):
    """Quotient of two polynomials by Horner's rule."""
    values = []
    for polynomial in coefficients:
        total = polynomial[0] * x
        total += polynomial[1]
        for c in polynomial[2:]:
            total *= x
            total += c
        values.append(total)
    return values[0] / values[1]


def norm_ppf(p):
    """Inverse standard normal distribution function on (0, 1), relative error about 1e-15."""
    p = np.asarray(p, dtype=np.float64)
    if not np.all((p > 0.0) & (p < 1.0)):
        raise ValueError("Probabilities must be finite and strictly inside (0, 1).")
    q = p - 0.5
    out = np.empty_like(p)
    central = np.abs(q) <= 0.425
    qc = q[central]
    out[central] = qc * _rational(_CENTRAL, 0.180625 - qc * qc)
    tail = ~central
    pt, qt = p[tail], q[tail]
    r = np.sqrt(-np.log(np.where(qt < 0.0, pt, 1.0 - pt)))
    far = r > 5.0
    size = np.empty_like(r)
    size[~far] = _rational(_MIDDLE, r[~far] - 1.6)
    size[far] = _rational(_FAR, r[far] - 5.0)
    out[tail] = np.where(qt < 0.0, -size, size)
    return out


# --- Brownian path constructions ---------------------------------------------------------

def brownian_matrix(fixing_times, construction="increments"):
    """Matrix A with W = A z for standard normal z, so that A A^T = min(t_i, t_j) exactly.

    increments: forward in time, one normal per step (the Cholesky factor).
    bridge: the last fixing first, then breadth first the fixing nearest each interval's midpoint.
    pca: eigenvectors of the covariance, largest eigenvalue first, signs fixed by the column sum.
    """
    times = validate_times(fixing_times)
    _validate_construction(construction)
    m = len(times)
    if construction == "increments":
        return np.tril(np.ones((m, 1)) * np.sqrt(np.diff(times, prepend=0.0)))
    if construction == "pca":
        eigenvalues, vectors = np.linalg.eigh(np.minimum.outer(times, times))
        eigenvalues, vectors = np.maximum(eigenvalues[::-1], 0.0), vectors[:, ::-1]
        signs = np.where(vectors.sum(axis=0) < 0.0, -1.0, 1.0)
        return vectors * signs * np.sqrt(eigenvalues)
    # Row 0 and time 0 stand for W_0 = 0; fixing i is row i.
    t = np.concatenate(([0.0], times))
    A = np.zeros((m + 1, m))
    A[m, 0] = math.sqrt(t[m])
    intervals = deque([(0, m)])
    column = 1
    while intervals:
        left, right = intervals.popleft()
        if right - left == 1:
            continue
        inside = np.arange(left + 1, right)
        mid = int(inside[np.argmin(np.abs(t[inside] - 0.5 * (t[left] + t[right])))])
        span = t[right] - t[left]
        A[mid] = (t[right] - t[mid]) / span * A[left] + (t[mid] - t[left]) / span * A[right]
        A[mid, column] = math.sqrt((t[mid] - t[left]) * (t[right] - t[mid]) / span)
        column += 1
        intervals.extend(((left, mid), (mid, right)))
    return A[1:]


def brownian_paths(u, fixing_times, construction="increments"):
    """Map uniforms of shape (paths, fixings) to Brownian values at the fixing times."""
    u = np.asarray(u, dtype=np.float64)
    A = brownian_matrix(fixing_times, construction)
    if u.ndim != 2 or u.shape[1] != len(A):
        raise ValueError("Uniform array must have shape (paths, fixings).")
    return norm_ppf(u) @ A.T


def average_variance_shares(model, contract, construction, max_coords=3):
    """Exact Sobol' indices of the arithmetic average for the leading coordinates.

    The average is sum_i c_i exp(sigma W_i - sigma^2 t_i / 2) with c_i = S_0 exp((r - q) t_i) / m
    and W = A z. For a set S of coordinates, with V = A_S A_S^T,

        Var(E[average | z_S]) = sum_{i,l} c_i c_l (exp(sigma^2 V_il) - 1).

    cumulative[k-1] is this for z_1..z_k over the total variance; first_order[k-1] for z_k alone.
    """
    _validate_int(max_coords, "max_coords", 1)
    times = np.asarray(contract.fixing_times)
    A = brownian_matrix(times, construction)
    c = model.spot / len(times) * np.exp((model.rate - model.dividend) * times)

    def explained(columns):
        return float(c @ np.expm1(model.volatility**2 * (columns @ columns.T)) @ c)

    total = explained(A)
    leading = range(1, min(max_coords, len(times)) + 1)
    return {"total_variance": total,
            "cumulative": tuple(explained(A[:, :k]) / total for k in leading),
            "first_order": tuple(explained(A[:, k - 1:k]) / total for k in leading)}


# --- Estimator ---------------------------------------------------------------------------

def student_t_critical(df, confidence=0.95):
    """c with P(|T| <= c) = confidence, for T Student-t with df degrees of freedom.

    With T = sqrt(df) tan(theta), P(|T| <= t) is a finite sum (Abramowitz and Stegun, 26.7.3-4),
    increasing in theta, so bisection solves for theta.
    """
    _validate_int(df, "Degrees of freedom", 1)
    if not 0.0 < confidence < 1.0:
        raise ValueError("Confidence level must lie strictly inside (0, 1).")

    def probability(theta):
        term = total = 1.0
        for k in range(1 + df % 2, df - 1, 2):
            term *= k / (k + 1.0) * math.cos(theta)**2
            total += term
        if df % 2 == 0:
            return math.sin(theta) * total
        tail = math.sin(theta) * math.cos(theta) * total if df > 1 else 0.0
        return 2.0 / math.pi * (theta + tail)

    low, high = 0.0, 0.5 * math.pi
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if probability(middle) < confidence else (low, middle)
    return math.sqrt(df) * math.tan(0.5 * (low + high))


@dataclass(frozen=True)
class RQMCEstimate:
    """Price with an error bar from independent randomisations.

    One independent observation is the mean over one whole scrambled point set. The points
    inside a set are dependent by design, so their spread says nothing about the error.
    """
    price: float
    standard_error: float
    interval: tuple
    degrees_of_freedom: int
    independent_samples: int
    path_evaluations: int
    fixing_evaluations: int
    coefficient: float | None
    randomisation_estimates: tuple


def _estimate(values, n_points, n_fixings, confidence, coefficient=None):
    """Price, standard error and Student-t interval from one value per randomisation."""
    R = len(values)
    price, error = float(values.mean()), float(values.std(ddof=1) / math.sqrt(R))
    half = student_t_critical(R - 1, confidence) * error
    return RQMCEstimate(price, error, (price - half, price + half), R - 1, R, int(n_points * R),
                        int(n_points * R) * n_fixings, coefficient, tuple(values.tolist()))


def randomised_means(integrand, dimension, n_points, n_randomisations, seed, block_size=4096):
    """Averages of one or more functions of standard normals over independent scrambled point sets.

    ``integrand`` maps normals of shape (paths, dimension) to a sequence of k arrays with one
    value per path. The result has shape (k, n_randomisations); each column is one independent
    observation and is unbiased for the k expectations.
    """
    _validate_int(n_points, "Point count", 1)
    _validate_int(n_randomisations, "Randomisation count", 2)
    _validate_int(block_size, "Block size", 1)
    if block_size & (block_size - 1):
        raise ValueError("Block size must be a power of two.")
    V = sobol_direction_numbers(dimension, reversed_bits=True)
    # Block b holds the points b ^ i, and Gray codes are linear under XOR, so every block is the
    # first one XORed with the single row of its first point.
    first_block = _sobol_rows(V, min(n_points, block_size))
    offsets = [_sobol_rows(V, 1, start) for start in range(0, n_points, block_size)]
    if not isinstance(seed, np.random.SeedSequence):
        seed = np.random.SeedSequence(seed)
    means = []
    for child in seed.spawn(n_randomisations):
        rng = np.random.default_rng(child)
        column_seeds = rng.integers(0, 1 << 32, size=(1, dimension), dtype=np.uint32)
        total = 0.0
        for b, offset in enumerate(offsets):
            points = first_block[:n_points - b * block_size] ^ offset
            values = integrand(norm_ppf(_scramble(points, column_seeds, rng)))
            total = total + np.array([v.sum() for v in values])
        means.append(total / n_points)
    # Contiguous rows: numpy rounds sums over strided ones differently in the last digit.
    return np.ascontiguousarray(np.transpose(means))


def randomisation_means(model, contract, n_points, n_randomisations, seed, construction, block_size=4096):
    """Mean arithmetic and geometric discounted payoff of each randomisation: two arrays."""
    times = contract.fixing_times
    A_T = np.ascontiguousarray(brownian_matrix(times, construction).T)

    def payoffs(z):
        paths = summary_from_brownian(model, times, z @ A_T)
        return contract.payoff(model, paths.arithmetic), contract.payoff(model, paths.geometric)

    return randomised_means(payoffs, len(times), n_points, n_randomisations, seed, block_size)


def fixed_control(model, contract, coefficient=1.0):
    """A geometric control with a coefficient chosen without data, such as 1."""
    return ControlFit(float(coefficient), 0, None, 0.0, 0.0, model_signature(model),
                      contract_signature(contract), "fixed")


def fit_rqmc_control(model, contract, *, n_points, n_randomisations, seed, construction="pca",
                     block_size=4096):
    """Fit the geometric control across pilot randomisations.

    The variance to minimise is that of a randomisation mean, so the best coefficient is
    Cov(A, G) / Var(G) of those means. It differs in general from the path-level coefficient of
    plain Monte Carlo (Hickernell, Lemieux and Owen, 2005).
    """
    means = randomisation_means(model, contract, n_points, n_randomisations, seed, construction, block_size)
    covariance, variance = np.cov(means)[:, 1]
    return ControlFit(float(covariance / variance) if variance > 0.0 else 0.0,
                      int(n_points * n_randomisations), seed, float(variance), float(covariance),
                      model_signature(model), contract_signature(contract),
                      "ok" if variance > 0.0 else "zero_control_variance")


def price_asian_rqmc(model, contract, n_points, n_randomisations, seed, construction,
                     control=None, *, confidence=0.95, block_size=4096):
    """Price a discrete arithmetic Asian put with scrambled Sobol' points.

    Quantity: E[exp(-rT) max(K - average, 0)] under GBM.

    Unbiased: every scrambled point is uniform on the unit cube, so each randomisation mean Y_r
    has the right expectation. With a control, Y_r - beta (G_r - E[G]) keeps it, because beta was
    fixed on an independent pilot and E[G], the geometric put price, is exact.

    Error bar: the R = n_randomisations means are independent and identically distributed; the
    n_points inside each are not independent. The standard error is their standard deviation
    over sqrt(R), and the interval uses Student-t with R - 1 degrees of freedom. It is exact for
    normally distributed means and approximate otherwise.

    Cost: path_evaluations counts all R * n_points paths. Pilot paths are not included.
    """
    coefficient = None
    if control is not None:
        if not isinstance(control, ControlFit):
            raise ValueError("Control must be None or a ControlFit.")
        if (control.model_signature != model_signature(model)
                or control.contract_signature != contract_signature(contract)):
            raise ValueError("Control provenance does not match the model and contract.")
        if control.seed is not None and control.seed == seed:
            raise ValueError("Pilot and evaluation seeds must be independent.")
        if not math.isfinite(control.coefficient):
            raise ValueError("Control coefficient must be finite.")
        coefficient = control.coefficient
    values, geometric = randomisation_means(model, contract, n_points, n_randomisations, seed,
                                            construction, block_size)
    if control is not None:
        values = values - coefficient * (geometric - geometric_put(model, contract))
    return _estimate(values, n_points, len(contract.fixing_times), confidence, coefficient)
