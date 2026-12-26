"""One arithmetic Asian put under stochastic volatility, priced four ways.

    python examples/asian_under_heston.py

The deterministic price at the end needs SciPy; everything else needs NumPy only.
"""
from time import perf_counter
import numpy as np

from mcpricing.conditioning import price_heston_asian
from mcpricing.gbm import AsianPut
from mcpricing.heston import Heston, heston_geometric_put
from mcpricing.heston_paths import simulate_averages

# The variance starts at 0.0175 and is pulled towards 0.0398 at speed kappa. xi is its own
# volatility, and rho its correlation with the stock. This is case B of the recorded studies.
model = Heston(spot=100., rate=0., v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)
contract = AsianPut(strike=100., fixing_times=tuple(i/12 for i in range(1, 13)), maturity=1.)
PATHS = 65536


def report(name, price, error, start):
    uncertainty = f"sampling SE {error:.1e}" if error is not None else "deterministic"
    print(f"{name:28s} {price:.8f}  {uncertainty}  {perf_counter()-start:.2f} s")


def averages(seed):
    a, g = simulate_averages(model, contract.fixing_times, (1,), PATHS, np.random.default_rng(seed), "exact")
    return a[0], g[0]


# 1. Average the discounted payoff.
start = perf_counter()
a, g = averages(seed=1)
payoff = contract.payoff(model, a)
report("plain Monte Carlo", payoff.mean(), payoff.std(ddof=1)/PATHS**.5, start)

# 2. Correct it by the error of the geometric put, whose price is known. The size of the
#    correction comes from separate pilot paths. The monthly approximation of integrated
#    variance can still bias the result, even with exact variance draws at fixing dates.
start = perf_counter()
pilot = [contract.payoff(model, x) for x in averages(seed=2)]
beta = np.cov(*pilot)[0, 1]/pilot[1].var(ddof=1)
a, g = averages(seed=3)
corrected = contract.payoff(model, a)-beta*(contract.payoff(model, g)-heston_geometric_put(model, contract).price)
report("geometric control", corrected.mean(), corrected.std(ddof=1)/PATHS**.5, start)

# 3. Compute the part of the payoff where the geometric average is below the strike,
#    and simulate only the small remainder.
start = perf_counter()
split = price_heston_asian(model, contract, n_paths=PATHS, seed=4)
report("known part + remainder", split.price, split.standard_error, start)

# 4. No simulation at all: integrate backwards over the average and the variance.
try:
    from mcpricing.heston_asian_reference import heston_asian_put_references
    start = perf_counter()
    report("deterministic recursion", heston_asian_put_references(model, contract.fixing_times, (100.,)).prices[0], None, start)
except ImportError:
    print("Install SciPy to compute the deterministic price.")
