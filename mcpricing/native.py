"""Python interface to the optional compiled C++17 Asian put kernel."""
from __future__ import annotations

import math
import numpy as np

from .asian import (
    AsianEstimate,
    ControlFit,
    contract_signature,
    geometric_put,
    model_signature,
)
from .gbm import AsianPut, GBM, validate_times
from .heston import Heston

try:
    from . import _native as _ext
except ImportError:
    _ext = None


def available() -> bool:
    """Return True if the compiled C++17 extension mcpricing._native is importable."""
    return _ext is not None


def use_native(backend: str) -> bool:
    """Resolve ``backend`` in {"auto", "numpy", "native"} to whether compiled code should run."""
    if backend == "numpy":
        return False
    if backend == "native":
        _require_native()
        return True
    if backend == "auto":
        return _ext is not None
    raise ValueError("Backend must be auto, numpy or native.")


def _require_native():
    if _ext is None:
        raise RuntimeError(
            "The optional native extension mcpricing._native is not available. "
            "Build it with a C++17 compiler (e.g. `python setup.py build_ext --inplace` "
            "or `pip install .`) or use mcpricing.asian directly."
        )
    return _ext


def _validate_int(value, name: str, minimum: int = 2, maximum: int | None = None) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer.")
    val = int(value)
    if val < minimum or (maximum is not None and val > maximum):
        if maximum is None:
            raise ValueError(f"{name} must be an integer of at least {minimum}.")
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}].")
    return val


def _validate_model_and_contract(model, contract) -> None:
    if not isinstance(model, GBM):
        raise TypeError("model must be a GBM instance.")
    if not isinstance(contract, AsianPut):
        raise TypeError("contract must be an AsianPut instance.")


def backend_info() -> dict:
    """Return runtime ISA dispatch and compiler metadata for the native extension."""
    ext = _require_native()
    return dict(ext.backend_info())


def fit_control(
    model: GBM,
    contract: AsianPut,
    *,
    pilot_paths: int,
    seed: int,
    threads: int = 1,
) -> ControlFit:
    """Fit a frozen geometric control variate on an independent pilot stream."""
    ext = _require_native()
    _validate_model_and_contract(model, contract)
    n = _validate_int(pilot_paths, "Pilot paths", 2, 1 << 53)
    s = _validate_int(seed, "Seed", 0, (1 << 64) - 1)
    t = _validate_int(threads, "Threads", 1, 1024)

    coefficient, variance, covariance = ext.fit_control(
        model.spot,
        model.rate,
        model.dividend,
        model.volatility,
        contract.strike,
        contract.maturity,
        list(contract.fixing_times),
        n,
        s,
        threads=t,
    )
    return ControlFit(
        float(coefficient),
        n,
        s,
        float(variance),
        float(covariance),
        model_signature(model),
        contract_signature(contract),
        "ok" if variance > 0 else "zero_control_variance",
    )


def price_asian(
    model: GBM,
    contract: AsianPut,
    *,
    n_paths: int,
    seed: int,
    method: str = "iid",
    control: ControlFit | None = None,
    threads: int = 1,
) -> AsianEstimate:
    """Price an arithmetic Asian put under GBM using the compiled C++17 kernel."""
    ext = _require_native()
    _validate_model_and_contract(model, contract)
    n = _validate_int(n_paths, "Paths", 2, 1 << 53)
    s = _validate_int(seed, "Seed", 0, (1 << 64) - 1)
    t = _validate_int(threads, "Threads", 1, 1024)

    if method not in ("iid", "antithetic", "geometric_cv"):
        raise ValueError("Method must be iid, antithetic or geometric_cv.")
    if method == "antithetic" and (n % 2 or n < 4):
        raise ValueError("Antithetic paths must be even and at least four.")

    coefficient = None
    coeff_val = 0.0
    known = 0.0
    if method == "geometric_cv":
        if not isinstance(control, ControlFit):
            raise ValueError("Geometric CV requires a frozen independent ControlFit.")
        if (
            control.model_signature != model_signature(model)
            or control.contract_signature != contract_signature(contract)
        ):
            raise ValueError("Control provenance does not match the model and contract.")
        if control.seed == s:
            raise ValueError("Pilot and production seeds must be independent.")
        if not math.isfinite(control.coefficient):
            raise ValueError("Control coefficient must be finite.")
        coefficient = float(control.coefficient)
        coeff_val = coefficient
        known = float(geometric_put(model, contract))

    mean, se, independent = ext.price_asian(
        model.spot,
        model.rate,
        model.dividend,
        model.volatility,
        contract.strike,
        contract.maturity,
        list(contract.fixing_times),
        n,
        s,
        method=method,
        coefficient=coeff_val,
        known_geometric=known,
        threads=t,
    )
    return AsianEstimate(
        float(mean),
        float(se),
        int(independent),
        n,
        n * len(contract.fixing_times),
        coefficient,
    )


def payoffs_from_shocks(
    model: GBM,
    contract: AsianPut,
    shocks,
    *,
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-path discounted arithmetic and geometric payoffs from supplied shocks."""
    ext = _require_native()
    _validate_model_and_contract(model, contract)
    arr = np.asarray(shocks, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(contract.fixing_times) or not np.all(np.isfinite(arr)):
        raise ValueError("Shocks must have finite shape (paths, fixings).")
    arr = np.ascontiguousarray(arr, dtype=np.float64)
    arith, geom = ext.payoffs_from_shocks(
        model.spot,
        model.rate,
        model.dividend,
        model.volatility,
        contract.strike,
        contract.maturity,
        list(contract.fixing_times),
        arr,
        backend=backend,
    )
    return np.asarray(arith, dtype=np.float64), np.asarray(geom, dtype=np.float64)


def smoothed_remainder(
    spot: float,
    strike: float,
    means,
    sds,
    normals,
    *,
    tolerance: float = 1e-7,
    threads: int = 1,
) -> np.ndarray:
    """Compiled conditioning.smoothed_remainder: the same arguments, the same values.

    Both apply the same quadrature to the same integral. The kernel gets the integrand from its Taylor
    series wherever the band is short, see native/smooth_kernel.hpp, and is the more accurate of the
    two in rounding. ``tolerance`` applies to the other paths. Broadcast arrays are not copied. The
    result does not depend on ``threads``.
    """
    ext = _require_native()
    return ext.smoothed_remainder(
        spot, strike, means, sds, normals, tolerance, _validate_int(threads, "Threads", 1, 1024)
    )


def remainder_derivatives(
    spot: float,
    strike: float,
    means,
    sds,
    normals,
    scale_means,
    scale_sds,
    *,
    tolerance: float = 1e-7,
    threads: int = 1,
) -> np.ndarray:
    """Compiled split_greeks.remainder_derivatives: shape (4, paths) for value, d/du, d2/du2, scale."""
    ext = _require_native()
    return ext.remainder_derivatives(
        spot, strike, means, sds, normals, scale_means, scale_sds, tolerance,
        _validate_int(threads, "Threads", 1, 1024),
    )


def qe_moments(model: Heston, fixing_times, normals, *, threads: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Compiled qe scheme of heston_paths.return_moments on one time grid, driven by supplied normals.

    ``normals`` has shape (fixings, steps per fixing interval, paths) and is not copied if it holds
    doubles, whatever its strides, so the points of a Sobol' sequence can be used where they are.
    Returns the means and the standard deviations of the log-returns given the variance path, each of
    shape (fixings, paths): the arguments of smoothed_remainder. The function also fits the argument
    ``moments`` of smooth_qmc.heston_remainder:  moments=lambda z: qe_moments(model, times, z).
    """
    ext = _require_native()
    return ext.qe_moments(
        model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi, model.rho,
        np.diff(validate_times(fixing_times), prepend=0.0), normals, _validate_int(threads, "Threads", 1, 1024),
    )


def heston_known_part(model: Heston, contract: AsianPut, *, tolerance: float = 1e-9) -> float:
    """Compiled conditioning.heston_known_part using the same Riccati recursion and sinh quadrature."""
    ext = _require_native()
    out = ext.heston_known_parts(
        model.spot, model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi, model.rho,
        list(contract.fixing_times), contract.maturity, [contract.strike], tolerance, False,
    )
    return float(out[0])


def heston_known_parts(model: Heston, fixing_times, strikes, *, maturity: float | None = None,
                       tolerance: float = 1e-9) -> np.ndarray:
    """Compiled heston_known_part for multiple strikes sharing one frequency evaluation."""
    ext = _require_native()
    times = validate_times(fixing_times)
    mat = float(times[-1]) if maturity is None else float(maturity)
    return np.asarray(
        ext.heston_known_parts(
            model.spot, model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi, model.rho,
            list(times), mat, [float(k) for k in strikes], tolerance, False,
        ),
        dtype=np.float64,
    )


def heston_known_derivatives(model: Heston, contract: AsianPut, *, tolerance: float = 1e-9) -> np.ndarray:
    """Compiled (value, d/d(log S0), d2/d(log S0)^2) of the Heston known part in one Fourier integral."""
    ext = _require_native()
    return np.asarray(
        ext.heston_known_parts(
            model.spot, model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi, model.rho,
            list(contract.fixing_times), contract.maturity, [contract.strike], tolerance, True,
        ),
        dtype=np.float64,
    )


def heston_block(model: Heston, fixing_times, steps: int, n: int, rng, scheme: str):
    """Draw one block of (means, sds, normals) in the exact RNG order of conditioning.price_heston_asian."""
    times = validate_times(fixing_times)
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    if scheme == "qe":
        vz, normals = np.empty((m, steps, n)), np.empty((m, n))
        for k in range(m):
            rng.standard_normal(out=vz[k])
            rng.standard_normal(out=normals[k])
        means, sds = qe_moments(model, times, vz)
        return means, sds, normals
    if scheme == "exact":
        means, sds, normals = np.empty((m, n)), np.empty((m, n)), np.empty((m, n))
        v, nonc = np.full(n, model.v0), np.empty(n)
        tilt, indep = model.rho / model.xi, 1.0 - model.rho**2
        carry, df = model.rate - model.dividend, 4.0 * model.kappa * model.theta / model.xi**2
        for k in range(m):
            gap = float(gaps[k])
            h = gap / steps
            decay = math.exp(-model.kappa * h)
            scale = model.xi**2 * (1.0 - decay) / (4.0 * model.kappa)
            factor = decay / scale
            v0 = v.copy()
            if steps == 1:
                np.multiply(v, factor, out=nonc)
                v_new = rng.noncentral_chisquare(df, nonc)
                v_new *= scale
                area = 0.5 * h * (v0 + v_new)
                v = v_new
            else:
                area = 0.5 * h * v0
                for i in range(steps):
                    np.multiply(v, factor, out=nonc)
                    v_new = rng.noncentral_chisquare(df, nonc)
                    v_new *= scale
                    v = v_new
                    area += (0.5 * h if i == steps - 1 else h) * v
            means[k] = carry * gap + tilt * (v - v0 - model.kappa * (model.theta * gap - area)) - 0.5 * area
            np.multiply(area, indep, out=sds[k])
            np.sqrt(sds[k], out=sds[k])
            rng.standard_normal(out=normals[k])
        return means, sds, normals
    from .heston_paths import return_moments
    parts = [(mean[0], sd[0], rng.standard_normal(n))
             for mean, sd in return_moments(model, times, (steps,), n, rng, scheme)]
    return tuple(np.array(x) for x in zip(*parts))
