"""Stage 2: independent verification of mcpricing/convolution.py.

Implements a genuinely different deterministic pricer from scratch that shares NO
code and NO change of variables with convolution.py:
  - Backward dynamic programming on the reduced value function V_k(z) in the
    Vecer (2001) linear ratio state variable z_k = (K - A_k) / S_{t_k} under the
    stock numeraire, with closed-form Black terminal step V_{m-1}(z), cubic-spline
    representation on a log-z grid, and Gauss-Legendre integration over the active
    interval Z in [-9, Z_cut(z)] (exact scipy.integrate.quad for m = 2).
  - Delta and Gamma from spot differentiation of V_0(K / S_0); Vega from central
    finite difference in sigma.

Compares price, delta, gamma, and vega against mcpricing.convolution.asian_put_reference
on a fixed prespecified grid:
  - the six workbench.asian_cases()
  - volatility 0.02 to 1.0
  - maturity 1 week to 5 years
  - 1 to 252 fixings
  - very uneven fixing gaps (1 day followed by 1 year, etc.)
  - far OTM and ITM strikes
  - negative rates and large dividends
  - runtime / grid-size limit probes for convolution.py
"""
import hashlib
import json
import math
import os
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy import integrate, interpolate, special

from mcpricing.convolution import asian_put_reference
from mcpricing.workbench import asian_cases

_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)
_GL96_X, _GL96_W = np.polynomial.legendre.leggauss(96)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Independent Vecer linear-ratio backward value-function pricer
# ---------------------------------------------------------------------------

def _black_v_last(z, dt_m, carry, sigma, m):
    """Exact V_{m-1}(z) = E[(z - (1/m) exp(R_m))^+] for z > 0, 0 for z <= 0."""
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    pos = z > 0.0
    if not np.any(pos):
        return out
    zp = z[pos]
    s = sigma * math.sqrt(dt_m)
    mu = (carry - 0.5 * sigma * sigma) * dt_m
    d2 = (np.log(m * zp) - mu) / s
    d1 = d2 - s
    out[pos] = zp * special.ndtr(d2) - (math.exp(carry * dt_m) / m) * special.ndtr(d1)
    return out


def _vecer_value_function_v1(times, rate, div, sigma, *, n_grid=500):
    """Backward induction from k = m-1 down to k = 1 returning evaluator for V_1(z).

    State z_k = (K - A_k) / S_{t_k}. Under stock numeraire on interval (t_k, t_{k+1}]:
      V_k(z) = exp((r - q) dt) E[ V_{k+1}( z exp(-mu_tilde - s Z) - 1/m ) ],
    where mu_tilde = (r - q + 0.5 sigma^2) dt, s = sigma sqrt(dt).
    """
    times = np.asarray(times, dtype=float)
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    carry = rate - div

    if m == 2:
        # V_1(z) is exact closed-form Black!
        def eval_v1(z):
            return _black_v_last(z, float(gaps[1]), carry, sigma, m)
        return eval_v1

    # Start at k = m-1 with exact V_{m-1}(z)
    def make_evaluator(y_grid, v_grid, E_rem):
        # Asymptote: V_k(z) = 0 for z <= exp(y_min); V_k(z) = z - E_rem for z >= exp(y_max)
        # Interpolate smooth excess V_k(z) on log(z) grid using cubic spline with exact slopes
        # dV/dy = z * dV/dz; at y_min -> 0, at y_max -> exp(y_max).
        cs = interpolate.CubicSpline(
            y_grid, v_grid,
            bc_type=((1, 0.0), (1, math.exp(float(y_grid[-1])))),
        )
        y_lo = float(y_grid[0])
        y_hi = float(y_grid[-1])

        def eval_fn(z):
            z_arr = np.asarray(z, dtype=float)
            res = np.zeros_like(z_arr)
            pos = z_arr > 0.0
            if not np.any(pos):
                return res
            zp = z_arr[pos]
            yp = np.log(zp)
            mid = (yp > y_lo) & (yp < y_hi)
            hi = yp >= y_hi
            sub = np.zeros_like(zp)
            if np.any(mid):
                sub[mid] = np.maximum(cs(yp[mid]), 0.0)
            if np.any(hi):
                sub[hi] = np.maximum(zp[hi] - E_rem, 0.0)
            res[pos] = sub
            return res

        return eval_fn

    # Initial evaluator for k = m - 1
    eval_next = lambda z, dt_m=float(gaps[-1]): _black_v_last(z, dt_m, carry, sigma, m)

    # Step backward k = m-2 down to 1
    for k in range(m - 2, 0, -1):
        dt = float(gaps[k + 1])  # gap from t_k to t_{k+1} (0-indexed: t_k = times[k-1], t_{k+1} = times[k])
        # Wait: gaps[j] = times[j] - times[j-1] (with times[-1] := 0), so gap from fixing k to k+1 (1-based)
        # is gaps[k]! Let's check:
        # 1-based fixing t_1 = times[0], gap_1 = gaps[0] = t_1 - 0.
        # 1-based fixing t_k = times[k-1], t_{k+1} = times[k], so t_{k+1} - t_k = gaps[k]!
        dt_step = float(gaps[k])
        s_step = sigma * math.sqrt(dt_step)
        mu_tilde = (carry + 0.5 * sigma * sigma) * dt_step
        growth = math.exp(carry * dt_step)

        # Remaining fixings after t_k (1-based): j = k+1 .. m -> 0-based indices k .. m-1
        t_now = float(times[k - 1])
        rem_times = times[k:] - t_now
        E_rem = float(np.sum(np.exp(carry * rem_times))) / m
        rem_sd = sigma * math.sqrt(float(rem_times[-1]))
        # Span enough log-z around log(E_rem) to reach exact asymptotes on both ends
        span = 11.0 * rem_sd + 1e-4
        y_center = math.log(E_rem)
        y_grid = np.linspace(y_center - span, y_center + span, n_grid)
        z_grid = np.exp(y_grid)

        # Active region: z * exp(-mu_tilde - s_step * Z) > 1/m <=> Z < (log(m*z) - mu_tilde)/s_step
        z_cut = (y_grid + math.log(m) - mu_tilde) / s_step
        z_hi = np.minimum(9.5, z_cut)
        z_lo = np.full_like(z_hi, -9.5)
        active = z_hi > z_lo

        v_grid = np.zeros(n_grid, dtype=float)
        if np.any(active):
            za = z_grid[active]
            lo_a = z_lo[active]
            hi_a = z_hi[active]
            half = 0.5 * (hi_a - lo_a)
            mid = 0.5 * (hi_a + lo_a)
            # Shape (n_active, 64)
            Z_nodes = mid[:, None] + half[:, None] * _GL64_X[None, :]
            phi_w = (np.exp(-0.5 * Z_nodes * Z_nodes) / math.sqrt(2.0 * math.pi)) * _GL64_W[None, :]
            u_next = za[:, None] * np.exp(-mu_tilde - s_step * Z_nodes) - (1.0 / m)
            v_next = eval_next(u_next)
            v_grid[active] = growth * half * np.sum(phi_w * v_next, axis=1)

        eval_next = make_evaluator(y_grid, v_grid, E_rem)

    return eval_next


def _vecer_price_only(spot, rate, div, sigma, times, strike, *, n_grid=500):
    """Price an arithmetic Asian put via Vecer linear-ratio backward induction."""
    times = np.asarray(times, dtype=float)
    m = len(times)
    T = float(times[-1])
    discount = math.exp(-rate * T)
    carry = rate - div

    if m == 1:
        v0 = float(_black_v_last(np.array([strike / spot]), T, carry, sigma, 1)[0])
        return discount * spot * v0

    eval_v1 = _vecer_value_function_v1(times, rate, div, sigma, n_grid=n_grid)
    dt1 = float(times[0])
    s1 = sigma * math.sqrt(dt1)
    mu1_tilde = (carry + 0.5 * sigma * sigma) * dt1
    growth1 = math.exp(carry * dt1)
    z0 = strike / spot
    z_cut = (math.log(m * z0) - mu1_tilde) / s1
    hi = min(10.0, z_cut)
    lo = -10.0
    if hi <= lo:
        return 0.0
    if m == 2:
        # Exact quad over smooth integrand on [lo, hi]
        def f(Z):
            u = z0 * math.exp(-mu1_tilde - s1 * Z) - 0.5
            v1 = float(eval_v1(np.array([u]))[0])
            return v1 * math.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi)
        val, _ = integrate.quad(f, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=200)
        return discount * spot * growth1 * val

    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    Z_nodes = mid + half * _GL96_X
    u_next = z0 * np.exp(-mu1_tilde - s1 * Z_nodes) - (1.0 / m)
    phi_w = (np.exp(-0.5 * Z_nodes * Z_nodes) / math.sqrt(2.0 * math.pi)) * _GL96_W
    v0 = growth1 * half * float(np.dot(phi_w, eval_v1(u_next)))
    return discount * spot * v0


def vecer_asian_put_and_greeks(spot, rate, div, sigma, times, strike, *, n_grid=500):
    """Price, delta, gamma, vega via Vecer backward induction (no shared code with convolution.py)."""
    times = np.asarray(times, dtype=float)
    m = len(times)
    T = float(times[-1])
    discount = math.exp(-rate * T)
    carry = rate - div

    if m == 1:
        s = sigma * math.sqrt(T)
        d1 = (math.log(spot / strike) + (carry + 0.5 * sigma * sigma) * T) / s
        d2 = d1 - s
        eq = math.exp(-div * T)
        er = math.exp(-rate * T)
        phi_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        return dict(
            price=strike * er * float(special.ndtr(-d2)) - spot * eq * float(special.ndtr(-d1)),
            delta=-eq * float(special.ndtr(-d1)),
            gamma=eq * phi_d1 / (spot * s),
            vega=spot * eq * phi_d1 * math.sqrt(T),
        )

    # Reuse V_1 for spot bumps (exact spot sensitivity!)
    eval_v1 = _vecer_value_function_v1(times, rate, div, sigma, n_grid=n_grid)
    dt1 = float(times[0])
    s1 = sigma * math.sqrt(dt1)
    mu1_tilde = (carry + 0.5 * sigma * sigma) * dt1
    growth1 = math.exp(carry * dt1)

    def price_at_spot(S):
        z0 = strike / S
        z_cut = (math.log(m * z0) - mu1_tilde) / s1
        hi = min(10.0, z_cut)
        lo = -10.0
        if hi <= lo:
            return 0.0
        if m == 2:
            def f(Z):
                u = z0 * math.exp(-mu1_tilde - s1 * Z) - 0.5
                v1 = float(eval_v1(np.array([u]))[0])
                return v1 * math.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi)
            val, _ = integrate.quad(f, lo, hi, epsabs=1e-13, epsrel=1e-12, limit=200)
            return discount * S * growth1 * val
        # Split integral at peak if needed; 96-pt GL on [lo, hi]
        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        Z_nodes = mid + half * _GL96_X
        u_next = z0 * np.exp(-mu1_tilde - s1 * Z_nodes) - (1.0 / m)
        phi_w = (np.exp(-0.5 * Z_nodes * Z_nodes) / math.sqrt(2.0 * math.pi)) * _GL96_W
        v0 = growth1 * half * float(np.dot(phi_w, eval_v1(u_next)))
        return discount * S * v0

    p0 = price_at_spot(spot)
    eps_s = 1e-4 * spot
    p_up = price_at_spot(spot + eps_s)
    p_dn = price_at_spot(spot - eps_s)
    delta = (p_up - p_dn) / (2.0 * eps_s)
    gamma = (p_up - 2.0 * p0 + p_dn) / (eps_s * eps_s)

    eps_v = max(1e-5, 1e-4 * sigma)
    pv_up = _vecer_price_only(spot, rate, div, sigma + eps_v, times, strike, n_grid=n_grid)
    pv_dn = _vecer_price_only(spot, rate, div, sigma - eps_v, times, strike, n_grid=n_grid)
    vega = (pv_up - pv_dn) / (2.0 * eps_v)
    return dict(price=p0, delta=delta, gamma=gamma, vega=vega)


# ---------------------------------------------------------------------------
# Fixed prespecified experiment grid
# ---------------------------------------------------------------------------

def build_grid():
    grid = []
    # 1. Six workbench.asian_cases()
    for c in asian_cases():
        m_dict = c["model"]
        ft = tuple(d / 365.0 for d in c["fixing_days"])
        grid.append(dict(
            id=f"wb-{c['case_id']}",
            spot=m_dict["spot"], rate=m_dict["rate"], div=m_dict["dividend"],
            vol=m_dict["volatility"], strike=c["strike"], ft=ft,
        ))
    m12 = tuple(k / 12.0 for k in range(1, 13))
    # 2. Volatility sweep 0.02 to 1.0
    for sig in [0.02, 0.05, 0.50, 1.00]:
        grid.append(dict(id=f"vol-{sig:.2f}", spot=100.0, rate=0.03, div=0.0, vol=sig, strike=100.0, ft=m12))
    # 3. Maturity sweep 1 week to 5 years
    grid.append(dict(id="mat-1w-m5", spot=100.0, rate=0.03, div=0.0, vol=0.25, strike=100.0,
                     ft=tuple((7.0 / 365.0) * k / 5.0 for k in range(1, 6))))
    grid.append(dict(id="mat-1m-m4", spot=100.0, rate=0.03, div=0.0, vol=0.25, strike=100.0,
                     ft=tuple((1.0 / 12.0) * k / 4.0 for k in range(1, 5))))
    grid.append(dict(id="mat-5y-m20", spot=100.0, rate=0.03, div=0.0, vol=0.25, strike=100.0,
                     ft=tuple(5.0 * k / 20.0 for k in range(1, 21))))
    grid.append(dict(id="mat-5y-vol1-m2", spot=100.0, rate=0.03, div=0.0, vol=1.0, strike=100.0, ft=(2.5, 5.0)))
    # 4. Fixing counts 1 to 252
    grid.append(dict(id="fix-2", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=100.0, ft=(0.5, 1.0)))
    grid.append(dict(id="fix-252", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=100.0,
                     ft=tuple(k / 252.0 for k in range(1, 253))))
    # 5. Very uneven fixing gaps
    grid.append(dict(id="uneven-1d-1y", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=100.0,
                     ft=(1.0 / 365.0, 1.0)))
    grid.append(dict(id="uneven-1d-2d-1y", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=100.0,
                     ft=(1.0 / 365.0, 2.0 / 365.0, 1.0)))
    grid.append(dict(id="uneven-mid-1d-gap", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=100.0,
                     ft=(0.5, 0.5 + 1.0 / 365.0, 1.0)))
    # 6. Far OTM and ITM strikes
    grid.append(dict(id="strike-far-otm-55", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=55.0, ft=m12))
    grid.append(dict(id="strike-far-itm-160", spot=100.0, rate=0.03, div=0.0, vol=0.2, strike=160.0, ft=m12))
    grid.append(dict(id="strike-far-otm-40-hi", spot=100.0, rate=0.03, div=0.0, vol=0.5, strike=40.0, ft=m12))
    grid.append(dict(id="strike-far-itm-200-hi", spot=100.0, rate=0.03, div=0.0, vol=0.5, strike=200.0, ft=m12))
    # 7. Negative rates and large dividends
    grid.append(dict(id="neg-rate-m05", spot=100.0, rate=-0.05, div=0.0, vol=0.25, strike=100.0, ft=m12))
    grid.append(dict(id="large-div-15", spot=100.0, rate=0.02, div=0.15, vol=0.25, strike=90.0, ft=m12))
    grid.append(dict(id="neg-r-large-q-3y", spot=100.0, rate=-0.03, div=0.10, vol=0.30, strike=80.0,
                     ft=tuple(3.0 * k / 12.0 for k in range(1, 13))))
    return grid


def probe_convolution_limits():
    """Probe where convolution.py slows down or loses accuracy (uneven gaps, large carry, large vol)."""
    probes = [
        ("uneven-1d-5y-m6", 100.0, 0.03, 0.0, 0.2, 100.0, (1.0 / 365.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        ("uneven-1h-1y-m3", 100.0, 0.03, 0.0, 0.2, 100.0, (1.0 / (365.0 * 24.0), 0.5, 1.0)),
        ("large-vol-2.0-5y-m4", 100.0, 0.03, 0.0, 2.0, 100.0, (1.25, 2.5, 3.75, 5.0)),
        ("tiny-vol-0.005-m12", 100.0, 0.05, 0.0, 0.005, 102.0, tuple(k / 12.0 for k in range(1, 13))),
        ("t0-fixing-zero", 100.0, 0.03, 0.0, 0.2, 100.0, (0.0, 0.5, 1.0)),
    ]
    rows = []
    for pid, S0, r, q, sig, K, ft in probes:
        mod = SimpleNamespace(spot=S0, rate=r, dividend=q, volatility=sig)
        con = SimpleNamespace(strike=K, fixing_times=ft, maturity=ft[-1])
        t0 = time.perf_counter()
        try:
            res = asian_put_reference(mod, con)
            elapsed = time.perf_counter() - t0
            rec = dict(
                id=pid, status="OK", seconds=round(elapsed, 3),
                grid_points=res.grid_points, price=res.price,
                refinement=res.refinement, mass_error=res.mass_error,
                forward_error=res.forward_error,
            )
            print(f"  {pid:22s}: OK ({elapsed:5.2f}s) N={res.grid_points:5d}, P={res.price:10.6f}, "
                  f"ref={res.refinement:.2e}, mass={res.mass_error:.2e}, fwd={res.forward_error:.2e}")
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            rec = dict(id=pid, status=f"{type(exc).__name__}: {exc}", seconds=round(elapsed, 3))
            print(f"  {pid:22s}: RAISED ({rec['status']})")
        rows.append(rec)
    return rows


def main():
    os.makedirs("results/verify-references-v1", exist_ok=True)
    grid = build_grid()
    rows = []

    print(f"{'case_id':22s} {'m':>3s} {'price':>10s} {'|dPrice|':>9s} {'|dDelta|':>9s} {'|dGamma|':>9s} {'|dVega|':>9s} {'conv_ref':>9s} {'N_conv':>6s}")
    print("-" * 100)

    for c in grid:
        mod = SimpleNamespace(spot=c["spot"], rate=c["rate"], dividend=c["div"], volatility=c["vol"])
        con = SimpleNamespace(strike=c["strike"], fixing_times=c["ft"], maturity=c["ft"][-1])
        t0 = time.perf_counter()
        conv = asian_put_reference(mod, con)
        t_conv = time.perf_counter() - t0

        t1 = time.perf_counter()
        vec = vecer_asian_put_and_greeks(c["spot"], c["rate"], c["div"], c["vol"], c["ft"], c["strike"], n_grid=800)
        t_vec = time.perf_counter() - t1

        dp = abs(conv.price - vec["price"])
        dd = abs(conv.delta - vec["delta"])
        dg = abs(conv.gamma - vec["gamma"])
        dv = abs(conv.vega - vec["vega"])

        rec = dict(
            id=c["id"], m=len(c["ft"]), vol=c["vol"], T=c["ft"][-1], strike=c["strike"],
            rate=c["rate"], div=c["div"],
            conv=dict(price=conv.price, delta=conv.delta, gamma=conv.gamma, vega=conv.vega,
                      refinement=conv.refinement, mass_error=conv.mass_error,
                      forward_error=conv.forward_error, grid_points=conv.grid_points,
                      seconds=round(t_conv, 3)),
            vecer=dict(**vec, seconds=round(t_vec, 3)),
            abs_diff=dict(price=dp, delta=dd, gamma=dg, vega=dv),
        )
        rows.append(rec)
        print(f"{c['id']:22s} {len(c['ft']):3d} {conv.price:10.6f} {dp:9.2e} {dd:9.2e} {dg:9.2e} {dv:9.2e} {conv.refinement:9.2e} {conv.grid_points:6d}")

    print("\n=== Convolution limit probes ===")
    limits = probe_convolution_limits()

    out = dict(
        metadata=dict(
            stage="Stage 2: independent Vecer backward value-function check of convolution.py",
            command="benchmarks/verify_references.py",
            python=sys.version.split()[0],
            platform=platform.platform(),
            numpy=np.__version__,
            source_hashes={
                "mcpricing/convolution.py": _sha256("mcpricing/convolution.py"),
                "benchmarks/verify_references.py": _sha256("benchmarks/verify_references.py"),
            },
        ),
        cases=rows,
        limit_probes=limits,
    )
    out_path = "results/verify-references-v1/stage2_convolution.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
