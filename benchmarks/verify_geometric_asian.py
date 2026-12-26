"""Stage 3: high-precision quadrature check of geometric Asian price (asian.py) and Greeks (portfolio.py)."""
import math

import numpy as np
from scipy import integrate

from mcpricing.asian import geometric_put
from mcpricing.gbm import AsianPut, GBM
from mcpricing.portfolio import geometric_put_greeks
from benchmarks.verify_common import build_gbm_grid, save_result


def quad_geometric_put_and_greeks(spot, rate, div, vol, fixing_times, strike):
    times = np.asarray(fixing_times, dtype=float)
    t_bar, tau_g = float(times.mean()), float(np.minimum.outer(times, times).mean())
    sd_g = vol * math.sqrt(tau_g)
    mu = math.log(spot) + (rate - div - 0.5 * vol * vol) * t_bar
    z_star = (math.log(strike) - mu) / sd_g
    if z_star < -38.0:
        return dict(price=0.0, delta=0.0, vega=0.0)
    lo, hi, disc, inv = min(z_star - 12.0, -12.0), min(z_star, 38.0), math.exp(-rate * float(times[-1])), 1.0 / math.sqrt(2.0 * math.pi)
    phi = lambda z: math.exp(-0.5 * z * z) * inv
    p = integrate.quad(lambda z: (strike - math.exp(mu + sd_g * z)) * phi(z), lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    d = integrate.quad(lambda z: -(math.exp(mu + sd_g * z) / spot) * phi(z), lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    v = integrate.quad(lambda z: -math.exp(mu + sd_g * z) * (-vol * t_bar + math.sqrt(tau_g) * z) * phi(z), lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
    return dict(price=disc * p, delta=disc * d, vega=disc * v)


def main():
    rows = []
    for c in build_gbm_grid():
        m, con = GBM(c["spot"], c["rate"], c["div"], c["vol"]), AsianPut(c["strike"], c["ft"], c["ft"][-1])
        p_c, g_c = geometric_put(m, con), geometric_put_greeks(m, con)
        q = quad_geometric_put_and_greeks(c["spot"], c["rate"], c["div"], c["vol"], c["ft"], c["strike"])
        diff = dict(price=abs(p_c - q["price"]), delta=abs(g_c.delta - q["delta"]), vega=abs(g_c.vega - q["vega"]))
        rows.append(dict(id=c["id"], m=len(c["ft"]), code=dict(price=p_c, delta=g_c.delta, vega=g_c.vega), quad=q, abs_diff=diff))
        print(f"{c['id']:22s} P={p_c:10.6f} dP={diff['price']:.2e} dD={diff['delta']:.2e} dV={diff['vega']:.2e}")

    max_d = {k: max(r["abs_diff"][k] for r in rows) for k in ("price", "delta", "vega")}
    print("Max abs diff:", max_d)
    save_result(
        "results/verify-references-v1/stage3_geometric_asian.json",
        "Stage 3: high-precision quadrature check of asian.py and portfolio.py geometric Asian formulas",
        ["mcpricing/asian.py", "mcpricing/portfolio.py", "benchmarks/verify_geometric_asian.py", "benchmarks/verify_common.py"],
        dict(max_abs_diff=max_d, cases=rows),
    )


if __name__ == "__main__":
    main()
