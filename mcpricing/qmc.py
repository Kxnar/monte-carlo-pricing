"""Randomised quasi-Monte Carlo: Sobol' sequences with hash-based Owen scrambling.

NumPy-only implementation using Joe-Kuo (2008) direction numbers up to 260
dimensions and Laine-Karras (2011) / Burley (2020) hash-based nested uniform
(Owen) scrambling.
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

# Precompute 16-bit reversal lookup table for fast vectorized 32-bit reversal.
def _make_rev16():
    x = np.arange(65536, dtype=np.uint32)
    out = np.zeros(65536, dtype=np.uint32)
    for bit in range(16):
        out |= ((x >> np.uint32(bit)) & np.uint32(1)) << np.uint32(15 - bit)
    return out


_REV16 = _make_rev16()


def _bitrev32(x):
    """Reverse the 32 bits of each uint32 element."""
    x = np.asarray(x, dtype=np.uint32)
    return (_REV16[x & np.uint32(0xFFFF)] << np.uint32(16)) | _REV16[x >> np.uint32(16)]


@lru_cache(maxsize=1)
def _load_joe_kuo_table():
    """Load Joe-Kuo direction-number parameters for dimensions 2..260."""
    text = resources.files("mcpricing").joinpath("data", "joe_kuo_260.txt").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [int(tok) for tok in stripped.split()]
        d, s, a = parts[0], parts[1], parts[2]
        ms = tuple(parts[3:])
        if len(ms) != s:
            raise ValueError(f"Malformed Joe-Kuo row for dimension {d}.")
        rows.append((d, s, a, ms))
    if len(rows) != MAX_SOBOL_DIM - 1:
        raise ValueError(f"Expected {MAX_SOBOL_DIM - 1} Joe-Kuo rows, got {len(rows)}.")
    return tuple(rows)


@lru_cache(maxsize=32)
def sobol_direction_numbers(dimension, *, reversed_bits=False):
    """Return 32-bit Sobol' direction matrix of shape (32, dimension), dtype uint32.

    Row k (0-indexed) stores direction number v_{k+1}, MSB-aligned (bit 31 = 2^-1).
    When ``reversed_bits`` is True, returns ``_bitrev32`` of the direction matrix so
    that Gray-code XOR directly yields bit-reversed Sobol' integers ready for
    Laine-Karras / Burley nested uniform scrambling.
    """
    if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, (int, np.integer)):
        raise ValueError("Dimension must be an integer.")
    if not 1 <= dimension <= MAX_SOBOL_DIM:
        raise ValueError(f"Dimension must be between 1 and {MAX_SOBOL_DIM}.")
    V = np.zeros((SOBOL_BITS, dimension), dtype=np.uint32)
    V[:, 0] = np.uint32(1) << np.arange(SOBOL_BITS - 1, -1, -1, dtype=np.uint32)
    table = _load_joe_kuo_table()
    for j in range(1, dimension):
        _, s, a, ms = table[j - 1]
        for k in range(1, s + 1):
            V[k - 1, j] = np.uint32(ms[k - 1]) << np.uint32(SOBOL_BITS - k)
        for k in range(s + 1, SOBOL_BITS + 1):
            v = V[k - 1 - s, j] ^ (V[k - 1 - s, j] >> np.uint32(s))
            for i in range(1, s):
                if (a >> (s - 1 - i)) & 1:
                    v ^= V[k - 1 - i, j]
            V[k - 1, j] = v
    if reversed_bits:
        V = _bitrev32(V)
    V.setflags(write=False)
    return V


def _validate_nonneg_int(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return int(value)


def _gray_xor_from_matrix(V, n, start=0):
    """Generate Gray-code Sobol' uint32 rows for indices [start, start + n)."""
    d = V.shape[1]
    if start == 0:
        # Recursive doubling: Gray code satisfies g(2^k + r) = 2^k ^ g(2^k - 1 - r),
        # so generating all n points requires exactly n - 1 row XORs.
        x = np.zeros((n, d), dtype=np.uint32)
        half = 1
        k = 0
        while half < n:
            end = min(2 * half, n)
            rem = end - half
            x[half:end] = x[half - rem:half][::-1] ^ V[k]
            half *= 2
            k += 1
        return x
    idx = np.arange(start, start + n, dtype=np.uint32)
    gray = idx ^ (idx >> np.uint32(1))
    bits = int(gray.max()).bit_length()
    x = np.zeros((n, d), dtype=np.uint32)
    for k in range(bits):
        mask = (gray >> np.uint32(k)) & np.uint32(1)
        if np.any(mask):
            x[mask.astype(bool)] ^= V[k]
    return x


def _gray_offset_row(V, index):
    """Compute a single (1, d) Sobol' row for Gray code of ``index``."""
    gray = index ^ (index >> 1)
    row = np.zeros(V.shape[1], dtype=np.uint32)
    k = 0
    while gray:
        if gray & 1:
            row ^= V[k]
        gray >>= 1
        k += 1
    return row


def sobol_uint32(n, dimension, *, start=0):
    """Return unscrambled Gray-code Sobol' points as 32-bit unsigned integers."""
    n = _validate_nonneg_int(n, "Point count", minimum=1)
    start = _validate_nonneg_int(start, "Start index", minimum=0)
    if start + n > (1 << SOBOL_BITS):
        raise ValueError(f"start + n must not exceed 2^{SOBOL_BITS}.")
    V = sobol_direction_numbers(dimension, reversed_bits=False)
    return _gray_xor_from_matrix(V, n, start=start)


def _laine_karras_scramble_reversed(y_rev, col_seeds, rng):
    """Apply Laine-Karras / Burley nested uniform scrambling to bit-reversed uint32 points.

    Each step in ``y = (y + seed) mod 2^32`` followed by ``y ^= y * c`` (with even
    ``c``) is a bijection on uint32 in which bit k (from LSB) is XORed with a
    function of strictly lower bits 0..k-1. Because ``y_rev`` is bit-reversed,
    lower bits correspond to MSB prefixes in [0, 1), so every dyadic elementary
    interval of a (t, m, s)-net is preserved identically.

    For any fixed input, ``y + seed`` is exactly uniform on {0, ..., 2^32 - 1}
    and the remaining operations are bijections, so the scrambled 32-bit prefix
    is exactly uniform on {0, ..., 2^32 - 1}. Adding independent continuous
    jitter in [2^-21, 1 - 2^-21] before scaling by 2^-32 keeps every coordinate
    strictly inside [2^-53, 1 - 2^-53] with floor(u * 2^32) == z identically
    (no float64 rounding across bin boundaries, never 0.0 or 1.0).
    """
    y = y_rev + col_seeds
    y ^= y * np.uint32(0x6C50B47C)
    y ^= y * np.uint32(0xB82F1E52)
    y ^= y * np.uint32(0xC7AFE638)
    y ^= y * np.uint32(0x8D22F6E6)
    z = _bitrev32(y)
    # In-place float64 conversion: u = (z + jitter) * 2^-32 in [2^-53, 1 - 2^-53].
    u = rng.random(z.shape)
    u *= 1.0 - 2.0**-20
    u += 2.0**-21
    u += z
    u *= 2.0**-32
    return u


def _as_rng(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def sobol_points(n, dimension, *, scramble=True, seed=None, start=0):
    """Generate ``n`` Sobol' points in ``(0, 1)^dimension`` (or ``[0, 1)^dimension`` unscrambled).

    Unscrambled points use Gray-code ordering with Joe-Kuo direction numbers and
    agree bit-for-bit with ``scipy.stats.qmc.Sobol(d=dimension, scramble=False)``.
    Scrambled points use Laine-Karras / Burley hash-based nested uniform (Owen)
    scrambling with independent sub-32-bit uniform jitter, so every point is
    marginally uniform on (0, 1), never exactly 0 or 1, and every (t, m, s)-net
    stratification property is preserved.
    """
    n = _validate_nonneg_int(n, "Point count", minimum=1)
    start = _validate_nonneg_int(start, "Start index", minimum=0)
    if start + n > (1 << SOBOL_BITS):
        raise ValueError(f"start + n must not exceed 2^{SOBOL_BITS}.")
    if not scramble:
        V = sobol_direction_numbers(dimension, reversed_bits=False)
        return _gray_xor_from_matrix(V, n, start=start).astype(np.float64) * (2.0**-SOBOL_BITS)
    rng = _as_rng(seed)
    V_rev = sobol_direction_numbers(dimension, reversed_bits=True)
    y_rev = _gray_xor_from_matrix(V_rev, n, start=start)
    col_seeds = rng.integers(0, 1 << 32, size=(1, dimension), dtype=np.uint32)
    return _laine_karras_scramble_reversed(y_rev, col_seeds, rng)


def norm_ppf(p):
    """Inverse standard normal CDF via Wichura (1988) Algorithm AS 241 (PPND16).

    Pure NumPy implementation accurate to ~1e-15 relative error across (0, 1).
    """
    p = np.asarray(p, dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("Probabilities must be finite and strictly inside (0, 1).")
    q = p - 0.5
    out = np.empty_like(p)

    central = np.abs(q) <= 0.425
    if np.any(central):
        qc = q[central]
        r = 0.180625 - qc * qc
        num = (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
                   + 6.7265770927008700853e4) * r + 4.5921953931549871457e4) * r
                  + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r
                 + 1.3314166789178437745e2) * r + 3.3871328727963666080e0)
        den = (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
                   + 3.9307895800092710610e4) * r + 2.1213794301586595867e4) * r
                  + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r
                 + 4.2313330701600911252e1) * r + 1.0)
        out[central] = qc * (num / den)

    tail = ~central
    if np.any(tail):
        pt = p[tail]
        qt = q[tail]
        rt = np.sqrt(-np.log(np.where(qt < 0.0, pt, 1.0 - pt)))
        res = np.empty_like(rt)
        mid = rt <= 5.0
        if np.any(mid):
            rm = rt[mid] - 1.6
            mn = (((((((7.74545014278341407640e-4 * rm + 2.27238449892691845833e-2) * rm
                      + 2.41780725177450611770e-1) * rm + 1.27045825245236838258e0) * rm
                     + 3.64784832476320460504e0) * rm + 5.76949722146069140550e0) * rm
                    + 4.63033784615654529590e0) * rm + 1.42343711074968357734e0)
            md = (((((((1.05075007164441684324e-9 * rm + 5.47593808499534494600e-4) * rm
                      + 1.51986665636164571966e-2) * rm + 1.48103976427480074590e-1) * rm
                     + 6.89767334985100004550e-1) * rm + 1.67638483018380384940e0) * rm
                    + 2.05319162663775882187e0) * rm + 1.0)
            res[mid] = mn / md
        far = ~mid
        if np.any(far):
            rf = rt[far] - 5.0
            fn = (((((((2.01033439929228813265e-7 * rf + 2.71155556874348757815e-5) * rf
                      + 1.24266094738807843860e-3) * rf + 2.65321895265761230930e-2) * rf
                     + 2.96560571828504891230e-1) * rf + 1.78482653991729133580e0) * rf
                    + 5.46378491116411436990e0) * rf + 6.65790464350110377720e0)
            fd = (((((((2.04426310338993978564e-15 * rf + 1.42151175831644588870e-7) * rf
                      + 1.84631831751005468180e-5) * rf + 7.86869131145613259100e-4) * rf
                     + 1.48753612908506148525e-2) * rf + 1.36929880922735805310e-1) * rf
                    + 5.99832206555887937690e-1) * rf + 1.0)
            res[far] = fn / fd
        out[tail] = np.where(qt < 0.0, -res, res)
    return out


def brownian_matrix(fixing_times, construction="increments"):
    """Linear map A of shape (m, m) such that W = Z @ A.T has exact covariance min(t_i, t_j).

    Supported constructions for arbitrary strictly increasing positive fixing times:
    - ``increments``: sequential forward increments (lower triangular Cholesky factor).
    - ``bridge``: breadth-first Brownian bridge starting from the terminal fixing,
      splitting each sub-interval at the fixing closest to its time midpoint.
    - ``pca``: eigendecomposition of the covariance matrix Sigma_{ij} = min(t_i, t_j),
      ordered by descending eigenvalue with canonical positive column sums.
    """
    times = validate_times(fixing_times)
    m = len(times)
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"Construction must be one of {CONSTRUCTIONS}, got {construction!r}.")
    if construction == "increments":
        dt = np.diff(times, prepend=0.0)
        A = np.zeros((m, m), dtype=np.float64)
        roots = np.sqrt(dt)
        for i in range(m):
            A[i, :i + 1] = roots[:i + 1]
        return A
    if construction == "bridge":
        A = np.zeros((m, m), dtype=np.float64)
        A[m - 1, 0] = math.sqrt(float(times[m - 1]))
        if m == 1:
            return A
        queue = deque([(-1, m - 1)])
        coord = 1
        while queue:
            left, right = queue.popleft()
            if right - left <= 1:
                continue
            t_l = 0.0 if left == -1 else float(times[left])
            t_r = float(times[right])
            t_mid = 0.5 * (t_l + t_r)
            # Pick the interior fixing closest to the time midpoint (tie-break to lower index).
            candidates = np.arange(left + 1, right)
            mid = int(candidates[int(np.argmin(np.abs(times[candidates] - t_mid)))])
            t_m = float(times[mid])
            span = t_r - t_l
            w_l = (t_r - t_m) / span
            w_r = (t_m - t_l) / span
            row_l = 0.0 if left == -1 else A[left]
            A[mid] = w_l * row_l + w_r * A[right]
            A[mid, coord] = math.sqrt((t_m - t_l) * (t_r - t_m) / span)
            coord += 1
            if mid - left > 1:
                queue.append((left, mid))
            if right - mid > 1:
                queue.append((mid, right))
        return A
    # Principal components: Sigma_{ij} = min(t_i, t_j).
    sigma = np.minimum.outer(times, times)
    eigvals, eigvecs = np.linalg.eigh(sigma)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    # Canonical sign convention so principal components are deterministic across BLAS/LAPACK.
    for j in range(m):
        if eigvecs[:, j].sum() < 0.0:
            eigvecs[:, j] = -eigvecs[:, j]
    return eigvecs * np.sqrt(eigvals)


def brownian_paths(u, fixing_times, construction="increments"):
    """Map uniform draws ``u`` of shape (n, m) in (0, 1) to Brownian values at ``fixing_times``."""
    times = validate_times(fixing_times)
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != len(times):
        raise ValueError("Uniform array must have shape (paths, fixings).")
    A = brownian_matrix(times, construction=construction)
    z = norm_ppf(u)
    return z @ A.T


def average_variance_shares(model, contract, construction, max_coords=3):
    """Exact closed-form Sobol' variance shares of the arithmetic average A.

    Under GBM, A = sum_i c_i exp(sigma W_i - 0.5 sigma^2 t_i) with
    c_i = (S_0 / m) exp((r - q) t_i) and W_i = sum_j A_{ij} Z_j.
    Because Z_j are independent standard normals, both the total variance and
    the conditional variance Var(E[A | Z_S]) are exact:

        Var(E[A | Z_S]) = sum_{i, l} c_i c_l (exp(sigma^2 V^S_{il}) - 1),

    where V^S_{il} = sum_{j in S} A_{ij} A_{lj}.

    Returns a dictionary containing:
    - ``total_variance``: exact Var(A)
    - ``cumulative``: exact closed Sobol' indices Var(E[A | Z_1..Z_k]) / Var(A)
      for k = 1, ..., min(max_coords, m)
    - ``first_order``: exact first-order Sobol' indices Var(E[A | Z_j]) / Var(A)
      for j = 1, ..., min(max_coords, m)
    """
    times = np.asarray(contract.fixing_times, dtype=np.float64)
    m = len(times)
    A = brownian_matrix(times, construction=construction)
    s2 = model.volatility ** 2
    c = (model.spot / m) * np.exp((model.rate - model.dividend) * times)
    weight = np.outer(c, c)
    sigma = np.minimum.outer(times, times)
    total_var = float(np.sum(weight * np.expm1(s2 * sigma)))
    k_max = min(_validate_nonneg_int(max_coords, "max_coords", minimum=1), m)
    cumulative = []
    first_order = []
    for k in range(1, k_max + 1):
        v_cum = A[:, :k] @ A[:, :k].T
        cumulative.append(float(np.sum(weight * np.expm1(s2 * v_cum))) / total_var)
        v_single = np.outer(A[:, k - 1], A[:, k - 1])
        first_order.append(float(np.sum(weight * np.expm1(s2 * v_single))) / total_var)
    return {
        "total_variance": total_var,
        "cumulative": tuple(cumulative),
        "first_order": tuple(first_order),
        "definition": "exact closed Sobol' index Var(E[A | Z_1..Z_k]) / Var(A) and first-order index Var(E[A | Z_k]) / Var(A)",
    }


def _student_t_two_sided_cdf(df, theta):
    """Exact P(|T_df| <= sqrt(df) * tan(theta)) via Abramowitz & Stegun 26.7.3-4."""
    s = math.sin(theta)
    c = math.cos(theta)
    c2 = c * c
    if df % 2 == 1:
        if df == 1:
            return (2.0 / math.pi) * theta
        term = 1.0
        total = 1.0
        for k in range(2, df - 1, 2):
            term *= (k / (k + 1.0)) * c2
            total += term
        return (2.0 / math.pi) * (theta + s * c * total)
    term = 1.0
    total = 1.0
    for k in range(1, df - 1, 2):
        term *= (k / (k + 1.0)) * c2
        total += term
    return s * total


def student_t_critical(df, confidence=0.95):
    """Exact two-sided Student-t critical value t_{(1 + confidence)/2, df} (NumPy/stdlib only)."""
    df = _validate_nonneg_int(df, "Degrees of freedom", minimum=1)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("Confidence level must lie strictly inside (0, 1).")
    if df == 1:
        return math.tan(0.5 * math.pi * confidence)
    if df == 2:
        return math.sqrt(2.0) * confidence / math.sqrt(1.0 - confidence * confidence)
    if df > 2000:
        # Four-term Cornish-Fisher expansion from the standard normal quantile (<1e-12 for df > 2000).
        z = float(norm_ppf(np.array([0.5 * (1.0 + confidence)]))[0])
        z2 = z * z
        g1 = (z2 + 1.0) * z / 4.0
        g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
        g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
        g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0
        return z + g1 / df + g2 / (df ** 2) + g3 / (df ** 3) + g4 / (df ** 4)
    lo, hi = 0.0, 0.5 * math.pi
    theta = 0.5 * (lo + hi)
    log_norm = (math.log(2.0) + math.lgamma(0.5 * (df + 1))
                - 0.5 * math.log(math.pi) - math.lgamma(0.5 * df))
    norm_const = math.exp(log_norm)
    for _ in range(60):
        val = _student_t_two_sided_cdf(df, theta) - confidence
        if abs(val) < 1e-15:
            break
        if val < 0.0:
            lo = theta
        else:
            hi = theta
        deriv = norm_const * (math.cos(theta) ** (df - 1))
        if deriv > 0.0:
            cand = theta - val / deriv
            theta = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            theta = 0.5 * (lo + hi)
    return math.sqrt(df) * math.tan(theta)


@dataclass(frozen=True)
class RQMCControlFit:
    """Frozen geometric control coefficient for RQMC pricing, with provenance."""
    coefficient: float
    kind: str
    n_points: int
    n_randomisations: int
    construction: str | None
    seed: int | None
    variance: float
    covariance: float
    model_signature: tuple
    contract_signature: tuple
    diagnostic: str = "ok"

    @property
    def provenance(self):
        return {
            "kind": self.kind,
            "model": self.model_signature,
            "contract": self.contract_signature,
            "n_points": self.n_points,
            "n_randomisations": self.n_randomisations,
            "construction": self.construction,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class RQMCEstimate:
    """RQMC Asian put price estimate with Student-t confidence interval.

    One independent observation is one complete randomisation (the mean over
    its ``n_points`` scrambled Sobol' points). The points inside a single
    randomisation are correlated low-discrepancy points and are not independent.
    """
    price: float
    standard_error: float
    interval: tuple
    confidence: float
    degrees_of_freedom: int
    independent_samples: int
    n_points: int
    n_randomisations: int
    path_evaluations: int
    fixing_evaluations: int
    construction: str
    coefficient: float | None = None
    randomisation_estimates: tuple = ()


def fixed_control(model, contract, coefficient=1.0):
    """Wrap a deterministic (unfitted) geometric control coefficient such as 1.0."""
    if isinstance(coefficient, (bool, np.bool_)) or not isinstance(coefficient, (int, float, np.number)) or not math.isfinite(coefficient):
        raise ValueError("Control coefficient must be a finite number.")
    return RQMCControlFit(
        coefficient=float(coefficient),
        kind="fixed",
        n_points=0,
        n_randomisations=0,
        construction=None,
        seed=None,
        variance=0.0,
        covariance=0.0,
        model_signature=model_signature(model),
        contract_signature=contract_signature(contract),
        diagnostic="fixed_deterministic",
    )


def _rqmc_randomisation_means(model, contract, n_points, n_randomisations, seed,
                              construction, block_size, include_geometric):
    """Evaluate per-randomisation arithmetic (and optionally geometric) payoff means."""
    times = contract.fixing_times
    m = len(times)
    if m > MAX_SOBOL_DIM:
        raise ValueError(f"Fixing count {m} exceeds maximum Sobol' dimension {MAX_SOBOL_DIM}.")
    A_T = np.ascontiguousarray(brownian_matrix(times, construction=construction).T)
    V_rev = sobol_direction_numbers(m, reversed_bits=True)
    is_pow2_block = (block_size & (block_size - 1)) == 0
    base_block = _gray_xor_from_matrix(V_rev, min(n_points, block_size), start=0) if is_pow2_block else None

    if isinstance(seed, np.random.SeedSequence):
        children = seed.spawn(n_randomisations)
    else:
        children = np.random.SeedSequence(seed).spawn(n_randomisations)

    arith_means = np.empty(n_randomisations, dtype=np.float64)
    geom_means = np.empty(n_randomisations, dtype=np.float64) if include_geometric else None

    for r in range(n_randomisations):
        rng = np.random.default_rng(children[r])
        col_seeds = rng.integers(0, 1 << 32, size=(1, m), dtype=np.uint32)
        arith_sum = 0.0
        geom_sum = 0.0
        for start in range(0, n_points, block_size):
            b = min(block_size, n_points - start)
            if is_pow2_block:
                if start == 0:
                    y_rev = base_block[:b]
                else:
                    y_rev = base_block[:b] ^ _gray_offset_row(V_rev, start)
            else:
                y_rev = _gray_xor_from_matrix(V_rev, b, start=start)
            u = _laine_karras_scramble_reversed(y_rev, col_seeds, rng)
            W = norm_ppf(u) @ A_T
            summary = summary_from_brownian(model, times, W)
            arith_sum += float(contract.payoff(model, summary.arithmetic).sum())
            if include_geometric:
                geom_sum += float(contract.payoff(model, summary.geometric).sum())
        arith_means[r] = arith_sum / n_points
        if include_geometric:
            geom_means[r] = geom_sum / n_points
    return arith_means, geom_means


def fit_rqmc_control(model, contract, *, n_points, n_randomisations, seed,
                     construction="pca", block_size=4096):
    """Fit a geometric control coefficient across independent pilot RQMC randomisations.

    Following Hickernell, Lemieux and Owen (2005), the variance-minimising control
    coefficient for RQMC is Cov(Y_bar, G_bar) / Var(G_bar) across independent
    randomisation averages, which generally differs from the path-level plain-MC
    coefficient Cov(Y, G) / Var(G).
    """
    n_points = _validate_nonneg_int(n_points, "Point count", minimum=1)
    n_randomisations = _validate_nonneg_int(n_randomisations, "Randomisation count", minimum=2)
    block_size = _validate_nonneg_int(block_size, "Block size", minimum=1)
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"Construction must be one of {CONSTRUCTIONS}, got {construction!r}.")
    arith_means, geom_means = _rqmc_randomisation_means(
        model, contract, n_points, n_randomisations, seed, construction,
        block_size, include_geometric=True,
    )
    cov = np.cov(arith_means, geom_means, ddof=1)
    covariance = float(cov[0, 1])
    variance = float(cov[1, 1])
    coefficient = covariance / variance if variance > 0.0 else 0.0
    return RQMCControlFit(
        coefficient=coefficient,
        kind="rqmc_pilot",
        n_points=n_points,
        n_randomisations=n_randomisations,
        construction=construction,
        seed=seed,
        variance=variance,
        covariance=covariance,
        model_signature=model_signature(model),
        contract_signature=contract_signature(contract),
        diagnostic="ok" if variance > 0.0 else "zero_control_variance",
    )


def price_asian_rqmc(model, contract, n_points, n_randomisations, seed, construction,
                     control=None, *, confidence=0.95, block_size=4096):
    """Price a discrete arithmetic Asian put by Owen-scrambled Sobol' RQMC.

    Quantity estimated:
        Risk-neutral discounted price E[exp(-r T) max(K - A, 0)] under GBM,
        where A is the arithmetic average across ``contract.fixing_times``.

    Unbiasedness:
        Each randomisation applies an independent hash-based nested uniform
        (Owen) scramble with sub-32-bit uniform jitter to the Sobol' point set,
        so every point is marginally uniform on (0, 1)^m with independent
        coordinates. Mapping through ``norm_ppf`` and a linear map A satisfying
        A A^T = min(t_i, t_j) gives exact GBM path marginals. By linearity of
        expectation, each randomisation average Y_r is unbiased. With a frozen
        independent control coefficient beta and exact geometric put price
        mu_G = geometric_put(model, contract), Y_r - beta (G_r - mu_G) is also
        unbiased.

    Independent observations and error bars:
        One randomisation (the mean over its ``n_points`` points) is one
        independent observation; the points inside a randomisation are not
        independent. The standard error is std(Y_1..Y_R, ddof=1) / sqrt(R)
        across the R = ``n_randomisations`` independent randomisations, and the
        returned interval uses the two-sided Student-t critical value with
        R - 1 degrees of freedom.

    Counted costs:
        ``path_evaluations = n_randomisations * n_points`` and
        ``fixing_evaluations = path_evaluations * len(contract.fixing_times)``.
        Wall-clock timing of this function includes Sobol' generation, Owen
        scrambling, inverse-normal transformation, path construction, and payoff
        evaluation; any pilot control fit is timed separately.
    """
    n_points = _validate_nonneg_int(n_points, "Point count", minimum=1)
    n_randomisations = _validate_nonneg_int(n_randomisations, "Randomisation count", minimum=2)
    block_size = _validate_nonneg_int(block_size, "Block size", minimum=1)
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"Construction must be one of {CONSTRUCTIONS}, got {construction!r}.")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("Confidence level must lie strictly inside (0, 1).")

    coefficient = None
    known = None
    if control is not None:
        if not isinstance(control, (ControlFit, RQMCControlFit)):
            raise ValueError("Control must be None, ControlFit, or RQMCControlFit.")
        if (control.model_signature != model_signature(model)
                or control.contract_signature != contract_signature(contract)):
            raise ValueError("Control provenance does not match the model and contract.")
        if control.seed is not None and control.seed == seed:
            raise ValueError("Pilot and evaluation seeds must be independent.")
        if not math.isfinite(control.coefficient):
            raise ValueError("Control coefficient must be finite.")
        coefficient = float(control.coefficient)
        known = geometric_put(model, contract)

    arith_means, geom_means = _rqmc_randomisation_means(
        model, contract, n_points, n_randomisations, seed, construction,
        block_size, include_geometric=(control is not None),
    )
    if control is not None:
        values = arith_means - coefficient * (geom_means - known)
    else:
        values = arith_means

    price = float(values.mean())
    df = n_randomisations - 1
    se = float(values.std(ddof=1) / math.sqrt(n_randomisations))
    half_width = student_t_critical(df, confidence) * se
    total_paths = n_randomisations * n_points
    return RQMCEstimate(
        price=price,
        standard_error=se,
        interval=(price - half_width, price + half_width),
        confidence=float(confidence),
        degrees_of_freedom=df,
        independent_samples=n_randomisations,
        n_points=n_points,
        n_randomisations=n_randomisations,
        path_evaluations=total_paths,
        fixing_evaluations=total_paths * len(contract.fixing_times),
        construction=construction,
        coefficient=coefficient,
        randomisation_estimates=tuple(float(v) for v in values),
    )


