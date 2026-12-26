"""Stage 3: independent high-precision numerical integration verification of
closed-form geometric Asian put price (mcpricing/asian.py) and Greeks
(mcpricing/portfolio.py).
"""
import hashlib
import json
import math
import os
import platform
import sys

import numpy as np
from scipy import integrate

from mcpricing.asian import geometric_put
from mcpricing.gbm import AsianPut, GBM
from mcpricing.portfolio import geometric_put_greeks
from benchmarks.verify_references import build_grid


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def quad_geometric_put_and_greeks(spot, rate, div, vol, fixing_times, strike):
    """High-precision numerical integration of geometric Asian put price, delta, vega."""
    times = np.asarray(fixing_times, dtype=float)
    T = float(times[-1])
    t_bar = float(times.mean())
    tau_g = float(np.minimum.outer(times, times).mean())
    sd_g = vol * math.sqrt(tau_g)
    mu = math.log(spot) + (rate - div - 0.5 * vol * vol) * t_bar
    z_star = (math.log(strike) - mu) / sd_g
    disc = math.exp(-rate * T)
    lo = min(z_star - 12.0, -12.0)
    if z_star < -38.0:
        return dict(price=0.0, delta=0.0, vega=0.0)
    hi = min(z_star, 38.0)

    inv_s2p = 1.0 / math.sqrt(2.0 * math.pi)

    def f_price(z):
        return (strike - math.exp(mu + sd_g * z)) * math.exp(-0.5 * z * z) * inv_s2p

    def f_delta(z):
        return -(math.exp(mu + sd_g * z) / spot) * math.exp(-0.5 * z * z) * inv_s2p

    def f_vega(z):
        # Pathwise d/dsigma of (K - G)^+ on {G < K}: -G * (-sigma * t_bar + sqrt(tau_g) * z)
        return -math.exp(mu + sd_g * z) * (-vol * t_bar + math.sqrt(tau_g) * z) * math.exp(-0.5 * z * z) * inv_s2p

    p_val, _ = integrate.quad(f_price, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)
    d_val, _ = integrate.quad(f_delta, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)
    v_val, _ = integrate.quad(f_vega, lo, hi, epsabs=1e-14, epsrel=1e-13, limit=200)
    return dict(price=disc * p_val, delta=disc * d_val, vega=disc * v_val)


def main():
    os.makedirs("results/verify-references-v1", exist_ok=True)
    grid = build_grid()
    rows = []
    max_dp = max_dd = max_dv = 0.0

    print(f"{'case_id':22s} {'m':>3s} {'price':>11s} {'|dPrice|':>10s} {'|dDelta|':>10s} {'|dVega|':>10s}")
    print("-" * 74)
    for c in grid:
        model = GBM(c["spot"], c["rate"], c["div"], c["vol"])
        contract = AsianPut(c["strike"], c["ft"], c["ft"][-1])
        p_code = geometric_put(model, contract)
        g_code = geometric_put_greeks(model, contract)
        q_ref = quad_geometric_put_and_greeks(c["spot"], c["rate"], c["div"], c["vol"], c["ft"], c["strike"])
        dp = abs(p_code - q_ref["price"])
        dd = abs(g_code.delta - q_ref["delta"])
        dv = abs(g_code.vega - q_ref["vega"])
        max_dp = max(max_dp, dp)
        max_dd = max(max_dd, dd)
        max_dv = max(max_dv, dv)
        rows.append(dict(
            id=c["id"], m=len(c["ft"]),
            code=dict(price=p_code, delta=g_code.delta, vega=g_code.vega),
            quad=q_ref,
            abs_diff=dict(price=dp, delta=dd, vega=dv),
        ))
        print(f"{c['id']:22s} {len(c['ft']):3d} {p_code:11.6f} {dp:10.3e} {dd:10.3e} {dv:10.3e}")

    print(f"\nMax across all {len(rows)} cases: |dPrice|={max_dp:.3e}, |dDelta|={max_dd:.3e}, |dVega|={max_dv:.3e}")

    out = dict(
        metadata=dict(
            stage="Stage 3: high-precision quadrature check of asian.py and portfolio.py geometric Asian formulas",
            command="benchmarks/verify_geometric_asian.py",
            python=sys.version.split()[0],
            platform=platform.platform(),
            numpy=np.__version__,
            source_hashes={
                "mcpricing/asian.py": _sha256("mcpricing/asian.py"),
                "mcpricing/portfolio.py": _sha256("mcpricing/portfolio.py"),
                "benchmarks/verify_geometric_asian.py": _sha256("benchmarks/verify_geometric_asian.py"),
            },
        ),
        max_abs_diff=dict(price=max_dp, delta=max_dd, vega=max_dv),
        cases=rows,
    )
    out_path = "results/verify-references-v1/stage3_geometric_asian.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
