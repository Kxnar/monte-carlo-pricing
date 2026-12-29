"""Native gamma-only estimators for equally spaced down-and-out puts."""

from dataclasses import dataclass
import math

import numpy as np

from .barrier import _discount, _validate_model_contract
from .barrier_gamma import _log_ratio
from .native import _require_native, _validate_int


@dataclass(frozen=True)
class SpotGamma:
    method: str
    gamma: float
    gamma_se: float
    independent_samples: int
    transitions: int
    integer_choices: int
    random_words: int


def estimate_spot_gamma(model, contract, *, n_paths, seed, method="integrated"):
    """Discounted spot gamma and its estimated standard error, using C++17.

    "cycles" integrates the first shock, "integrated" additionally integrates
    the longest negative cycle, "survival" differentiates one-step survival
    with an analytic last step. One check is deterministic. Each transition
    uses one inverse normal (truncated for survival near the barrier).
    Cycle methods also choose one integer per transition and can exit early.
    random_words counts consumed 32-bit Philox words, including rejections.

    See docs/CYCLE_GAMMA.md for the supported numerical range, estimator
    derivation and comparison. Use barrier_gamma.estimate_barrier_gamma for
    simultaneous price and delta or for the pure Python implementation.
    """
    _validate_model_contract(model, contract)
    n = _validate_int(n_paths, "Paths", 2, 1 << 53)
    seed = _validate_int(seed, "Seed", 0, (1 << 64) - 1)
    m = len(contract.monitoring_times)
    dt = contract.maturity / m
    steps = np.diff(contract.monitoring_times, prepend=0.)
    if np.any(np.abs(steps - dt) > 8 * np.finfo(float).eps * contract.maturity):
        raise ValueError("Native gamma requires equally spaced monitoring dates")
    mu = (model.rate - model.dividend - .5 * model.volatility**2) * dt
    s = model.volatility * math.sqrt(dt)
    scale = _discount(model, contract) * (contract.strike / model.spot) / model.spot
    gamma, se, moves, words = _require_native().barrier_gamma(
        _log_ratio(model.spot, contract.barrier), _log_ratio(contract.strike, contract.barrier),
        mu, s, scale, m, n if m > 1 else 2, seed, method,
    )
    return SpotGamma(method, gamma, se, n if m > 1 else 0, moves,
                     moves if method != "survival" else 0, words)
