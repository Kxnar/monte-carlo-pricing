"""Stage 2: independent Vecer linear-ratio backward DP verification of convolution.py."""
import math
import time
from types import SimpleNamespace

import numpy as np
from scipy import integrate, interpolate, special

from mcpricing.convolution import asian_put_reference
from benchmarks.verify_common import GL64_W, GL64_X, build_gbm_grid, save_result

GL96_X, GL96_W = np.polynomial.legendre.leggauss(96)


def _black_v_last(z, dt_m, carry, sigma, m):
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    pos = z > 0.0
    if not np.any(pos):
        return out
    zp, s = z[pos], sigma * math.sqrt(dt_m)
    mu = (carry - 0.5 * sigma * sigma) * dt_m
    d2 = (np.log(m * zp) - mu) / s
    out[pos] = zp * special.ndtr(d2) - (math.exp(carry * dt_m) / m) * special.ndtr(d2 - s)
    return out


def _vecer_v1(times, rate, div, sigma, n_grid=800):
    """Backward induction in z_k = (K - A_k) / S_{t_k} under the stock numeraire."""
    times = np.asarray(times, dtype=float)
    gaps, m, carry = np.diff(times, prepend=0.0), len(times), rate - div
    eval_next = lambda z, dt_m=float(gaps[-1]): _black_v_last(z, dt_m, carry, sigma, m)
    if m == 2:
        return eval_next

    for k in range(m - 2, 0, -1):
        dt_step = float(gaps[k])
        s_step, mu_t, growth = sigma * math.sqrt(dt_step), (carry + 0.5 * sigma * sigma) * dt_step, math.exp(carry * dt_step)
        rem_t = times[k:] - float(times[k - 1])
        E_rem = float(np.sum(np.exp(carry * rem_t))) / m
        span = 11.0 * sigma * math.sqrt(float(rem_t[-1])) + 1e-4
        y_grid = np.linspace(math.log(E_rem) - span, math.log(E_rem) + span, n_grid)
        z_grid = np.exp(y_grid)
        z_hi = np.minimum(9.5, (y_grid + math.log(m) - mu_t) / s_step)
        active = z_hi > -9.5
        v_grid = np.zeros(n_grid)
        if np.any(active):
            half, mid = 0.5 * (z_hi[active] + 9.5), 0.5 * (z_hi[active] - 9.5)
            Z = mid[:, None] + half[:, None] * GL64_X[None, :]
            phi_w = (np.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi)) * GL64_W[None, :]
            v_grid[active] = growth * half * np.sum(phi_w * eval_next(z_grid[active, None] * np.exp(-mu_t - s_step * Z) - 1.0 / m), axis=1)

        cs = interpolate.CubicSpline(y_grid, v_grid, bc_type=((1, 0.0), (1, math.exp(float(y_grid[-1])))))
        y_lo, y_hi, e_r = float(y_grid[0]), float(y_grid[-1]), E_rem

        def _make(cs=cs, y_lo=y_lo, y_hi=y_hi, e_r=e_r):
            def fn(z):
                za = np.asarray(z, dtype=float)
                res = np.zeros_like(za)
                pos = za > 0.0
                if not np.any(pos):
                    return res
                zp = za[pos]
                yp = np.log(zp)
                sub = np.zeros_like(zp)
                mid_m, hi_m = (yp > y_lo) & (yp < y_hi), yp >= y_hi
                if np.any(mid_m):
                    sub[mid_m] = np.maximum(cs(yp[mid_m]), 0.0)
                if np.any(hi_m):
                    sub[hi_m] = np.maximum(zp[hi_m] - e_r, 0.0)
                res[pos] = sub
                return res
            return fn
        eval_next = _make()
    return eval_next


def _vecer_price(spot, rate, div, sigma, times, strike, eval_v1=None, n_grid=800):
    times = np.asarray(times, dtype=float)
    m, T, carry = len(times), float(times[-1]), rate - div
    disc = math.exp(-rate * T)
    if m == 1:
        return disc * spot * float(_black_v_last(np.array([strike / spot]), T, carry, sigma, 1)[0])
    if eval_v1 is None:
        eval_v1 = _vecer_v1(times, rate, div, sigma, n_grid=n_grid)
    dt1 = float(times[0])
    s1, mu1, g1, z0 = sigma * math.sqrt(dt1), (carry + 0.5 * sigma * sigma) * dt1, math.exp(carry * dt1), strike / spot
    hi = min(10.0, (math.log(m * z0) - mu1) / s1)
    if hi <= -10.0:
        return 0.0
    if m == 2:
        val, _ = integrate.quad(
            lambda Z: float(eval_v1(np.array([z0 * math.exp(-mu1 - s1 * Z) - 0.5]))[0]) * math.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi),
            -10.0, hi, epsabs=1e-13, epsrel=1e-12, limit=200,
        )
        return disc * spot * g1 * val
    half, mid = 0.5 * (hi + 10.0), 0.5 * (hi - 10.0)
    Z = mid + half * GL96_X
    phi_w = (np.exp(-0.5 * Z * Z) / math.sqrt(2.0 * math.pi)) * GL96_W
    return disc * spot * g1 * half * float(np.dot(phi_w, eval_v1(z0 * np.exp(-mu1 - s1 * Z) - 1.0 / m)))


def vecer_asian_put_and_greeks(spot, rate, div, sigma, times, strike, n_grid=800):
    times = np.asarray(times, dtype=float)
    T, carry = float(times[-1]), rate - div
    if len(times) == 1:
        s = sigma * math.sqrt(T)
        d1 = (math.log(spot / strike) + (carry + 0.5 * sigma * sigma) * T) / s
        eq, er, phi = math.exp(-div * T), math.exp(-rate * T), math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        return dict(price=strike * er * float(special.ndtr(-(d1 - s))) - spot * eq * float(special.ndtr(-d1)),
                    delta=-eq * float(special.ndtr(-d1)), gamma=eq * phi / (spot * s), vega=spot * eq * phi * math.sqrt(T))
    v1 = _vecer_v1(times, rate, div, sigma, n_grid=n_grid)
    p0 = _vecer_price(spot, rate, div, sigma, times, strike, v1)
    es, ev = 1e-4 * spot, max(1e-5, 1e-4 * sigma)
    pu, pd = _vecer_price(spot + es, rate, div, sigma, times, strike, v1), _vecer_price(spot - es, rate, div, sigma, times, strike, v1)
    vu, vd = _vecer_price(spot, rate, div, sigma + ev, times, strike, n_grid=n_grid), _vecer_price(spot, rate, div, sigma - ev, times, strike, n_grid=n_grid)
    return dict(price=p0, delta=(pu - pd) / (2.0 * es), gamma=(pu - 2.0 * p0 + pd) / (es * es), vega=(vu - vd) / (2.0 * ev))


def probe_limits():
    probes = [
        ("uneven-1d-5y-m6", 100.0, 0.03, 0.0, 0.2, 100.0, (1.0 / 365.0, 1.0, 2.0, 3.0, 4.0, 5.0)),
        ("uneven-1h-1y-m3", 100.0, 0.03, 0.0, 0.2, 100.0, (1.0 / (365.0 * 24.0), 0.5, 1.0)),
        ("large-vol-2.0-5y-m4", 100.0, 0.03, 0.0, 2.0, 100.0, (1.25, 2.5, 3.75, 5.0)),
        ("tiny-vol-0.005-m12", 100.0, 0.05, 0.0, 0.005, 102.0, tuple(k / 12.0 for k in range(1, 13))),
        ("t0-fixing-zero", 100.0, 0.03, 0.0, 0.2, 100.0, (0.0, 0.5, 1.0)),
    ]
    rows = []
    for pid, S0, r, q, sig, K, ft in probes:
        t0 = time.perf_counter()
        try:
            res = asian_put_reference(SimpleNamespace(spot=S0, rate=r, dividend=q, volatility=sig),
                                      SimpleNamespace(strike=K, fixing_times=ft, maturity=ft[-1]))
            rec = dict(id=pid, status="OK", seconds=round(time.perf_counter() - t0, 3), grid_points=res.grid_points,
                       price=res.price, refinement=res.refinement, mass_error=res.mass_error, forward_error=res.forward_error)
        except Exception as exc:
            rec = dict(id=pid, status=f"{type(exc).__name__}: {exc}", seconds=round(time.perf_counter() - t0, 3))
        print(f"  {pid:22s}: {rec['status']}")
        rows.append(rec)
    return rows


def main():
    rows = []
    for c in build_gbm_grid():
        mod = SimpleNamespace(spot=c["spot"], rate=c["rate"], dividend=c["div"], volatility=c["vol"])
        con = SimpleNamespace(strike=c["strike"], fixing_times=c["ft"], maturity=c["ft"][-1])
        t0 = time.perf_counter()
        conv = asian_put_reference(mod, con)
        t_c = time.perf_counter() - t0
        t1 = time.perf_counter()
        vec = vecer_asian_put_and_greeks(c["spot"], c["rate"], c["div"], c["vol"], c["ft"], c["strike"])
        t_v = time.perf_counter() - t1
        diff = {k: abs(getattr(conv, k) - vec[k]) for k in ("price", "delta", "gamma", "vega")}
        rows.append(dict(
            id=c["id"], m=len(c["ft"]), vol=c["vol"], T=c["ft"][-1], strike=c["strike"], rate=c["rate"], div=c["div"],
            conv=dict(price=conv.price, delta=conv.delta, gamma=conv.gamma, vega=conv.vega,
                      refinement=conv.refinement, mass_error=conv.mass_error, forward_error=conv.forward_error,
                      grid_points=conv.grid_points, seconds=round(t_c, 3)),
            vecer=dict(**vec, seconds=round(t_v, 3)), abs_diff=diff,
        ))
        print(f"{c['id']:22s} P={conv.price:10.6f} dP={diff['price']:.2e} dD={diff['delta']:.2e} dG={diff['gamma']:.2e} dV={diff['vega']:.2e}")

    save_result(
        "results/verify-references-v1/stage2_convolution.json",
        "Stage 2: independent Vecer backward value-function check of convolution.py",
        ["mcpricing/convolution.py", "benchmarks/verify_references.py", "benchmarks/verify_common.py"],
        dict(cases=rows, limit_probes=probe_limits()),
    )


if __name__ == "__main__":
    main()
