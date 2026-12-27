"""Price an arithmetic Asian put to a requested standard error.

The method follows from the error measurements in results/frontier-v1:

    Black-Scholes            the deterministic recursion of convolution.py, at any error
    Heston                   known part + smoothed remainder (split_greeks.py)
    Heston, tiny errors      the deterministic recursion of heston_asian_reference.py (needs SciPy)

The simulation takes one variance step per month, or one per fixing if those are closer. In the cases of
results/split-v1 that leaves a bias of up to about 1e-5 on a spot of 100, so smaller errors go to the recursion.
Its default settings are good to about 1e-6 in the hardest one-year case (C); it does not aim for ``error``.

The number of paths comes from a pilot, and the estimate from fresh paths. Extending one run until
its own standard error looks small enough would favour samples that happen to look calm.
"""
from dataclasses import asdict, dataclass
import math
from time import perf_counter
import numpy as np

from .conditioning import smoothed_remainder
from .convolution import asian_put_reference
from .gbm import AsianPut, GBM
from .heston import Heston
from .heston_paths import return_moments
from .split_greeks import price_with_greeks

PILOT = 4096
STEPPING_FLOOR = 1e-7                 # of the spot; below this the time-stepping bias matters


@dataclass(frozen=True)
class TargetedPrice:
    price: float
    delta: float
    gamma: float
    vega: float | None                # for a relative change of all volatilities; None from the recursion
    standard_errors: tuple | None     # of the four; None without simulation
    method: str
    n_paths: int = 0
    plain_paths: float = 0.0          # that plain Monte Carlo would need, estimated from the pilot
    numerical_error: float | None = None


def _pilot(model, contract, steps, rng):
    """Paths the smoothed split needs per unit of 1 / error^2, with a margin, and the same for plain simulation."""
    parts = [(mean[0], sd[0], rng.standard_normal(PILOT))
             for mean, sd in return_moments(model, contract.fixing_times, (steps,), PILOT, rng, "exact")]
    means, sds, normals = (np.array(x) for x in zip(*parts))
    average = model.spot*np.exp(np.cumsum(means+sds*normals, axis=0)).mean(axis=0)
    values = smoothed_remainder(model.spot, contract.strike, means, sds, normals)
    discount = math.exp(-2*model.rate*contract.maturity)
    centred = (values-values.mean())**2
    variance = centred.mean()
    # The relative standard deviation of a sample variance is sqrt((kurtosis - 1) / paths). Allow for two.
    margin = 1+2*math.sqrt(max((centred**2).mean()/variance**2-1, 0)/PILOT) if variance > 0 else 1
    return discount*variance*margin, discount*np.maximum(contract.strike-average, 0).var()


def price_to_error(model, contract, error, *, seed, max_paths=2**24, diagnostics=False):
    """The put and its Greeks, with a standard error of the price of about ``error``.

    The estimate can miss the target when the pilot saw none of the rare paths that carry the variance.
    The evaluation paths supply an independent sampling error estimate. They can also miss rare
    paths, and the standard error cannot detect time-stepping bias.
    diagnostics=True checks conditional price integration on evaluation
    paths only. The deterministic methods have no such integral.
    """
    if not error > 0:
        raise ValueError("The error must be positive.")
    if isinstance(model, GBM):
        r = asian_put_reference(model, contract)
        return TargetedPrice(r.price, r.delta, r.gamma, model.volatility*r.vega, None, "deterministic recursion")
    if error < STEPPING_FLOOR*model.spot:
        try:
            from .heston_asian_reference import heston_asian_put_references
        except ImportError as missing:
            raise ValueError("Errors this small need the deterministic recursion, which needs SciPy.") from missing
        r = heston_asian_put_references(model, contract.fixing_times, (contract.strike,))
        return TargetedPrice(r.prices[0], r.deltas[0], r.gammas[0], None, None, "deterministic recursion")
    steps = math.ceil(12*max(np.diff(contract.fixing_times, prepend=0.0))-1e-9)
    pilot, evaluation = np.random.SeedSequence(seed).spawn(2)
    split, plain = _pilot(model, contract, steps, np.random.default_rng(pilot))
    n = max(math.ceil(split/error**2), PILOT)
    if n > max_paths:
        raise ValueError(f"This error needs about {n:,} paths, more than the limit of {max_paths:,}.")
    e = price_with_greeks(model, contract, n_paths=n, seed=evaluation, steps=steps, diagnostics=diagnostics)
    return TargetedPrice(e.price, e.delta, e.gamma, e.vega, e.standard_errors, "known part + simulated remainder",
                         n, plain/error**2, e.numerical_error)


def add_arguments(parser):
    parser.add_argument("--error", type=float, default=1e-4, help="target sampling standard error of the price (default 0.0001)")
    parser.add_argument("--diagnostics", action="store_true", help="check conditional integration on simulated prices")
    parser.add_argument("--strike", type=float, default=100.0)
    parser.add_argument("--maturity", type=float, default=1.0, help="in years")
    parser.add_argument("--fixings", type=int, default=12, help="number of equally spaced dates in the average")
    parser.add_argument("--volatility", type=float, help="constant volatility: Black-Scholes in place of Heston")
    parser.add_argument("--seed", type=int, default=1)
    for name, value in asdict(Heston()).items():
        parser.add_argument(f"--{name}", type=float, default=value, help=f"default {value}")


def run(args):
    """The command ``mcpricing asian``."""
    if args.fixings < 1:
        raise ValueError("Use at least one fixing.")
    market = dict(spot=args.spot, rate=args.rate, dividend=args.dividend)
    model = GBM(**market, volatility=args.volatility) if args.volatility is not None else Heston(
        **market, v0=args.v0, kappa=args.kappa, theta=args.theta, xi=args.xi, rho=args.rho)
    times = tuple(args.maturity*i/args.fixings for i in range(1, args.fixings+1))
    start = perf_counter()
    r = price_to_error(model, AsianPut(args.strike, times, args.maturity), args.error, seed=args.seed,
                       diagnostics=getattr(args, "diagnostics", False))
    seconds = perf_counter()-start
    print(f"Put on the average of {args.fixings} prices, strike {args.strike:g}, {args.maturity:g} year{'s' if args.maturity != 1 else ''}, "
          f"{'Black-Scholes' if isinstance(model, GBM) else 'Heston'}")
    for i, name in enumerate(("price", "delta", "gamma", "vega")):
        value = getattr(r, name)
        if value is not None:
            print(f"  {name:6s}{value:14.8f}"+(f"   standard error {r.standard_errors[i]:.1e}" if r.standard_errors else ""))
    print(f"Method: {r.method}, {seconds:.2f} s")
    if r.numerical_error is not None:
        print(f"Estimated integration error for the price {r.numerical_error:.3g} (excludes time-step bias)")
    if r.n_paths:
        print(f"Paths: {r.n_paths:,} after a pilot of {PILOT:,}. Plain Monte Carlo would need about {r.plain_paths:.1e}.")
        if r.standard_errors[0] > 1.25*args.error:
            print("The estimated sampling standard error of the price exceeds the target by more than 25%.")
