"""Shared independent helpers for benchmarks/verify_*.py scripts.

Provides independent (zero mcpricing internals) implementations of:
  - Pole-free Heston Riccati solver & Lewis quadrature (scipy.integrate.quad)
  - Full-truncation Euler antithetic Heston path generator
  - Exact brentq + 64-pt Gauss-Legendre smoothed remainder & vectorized 12-pt version
  - Noise-free Heston 2-fixing quadrature (exact CIR non-central chi-square + trapezoid)
  - Shared 26-case GBM Asian stress grid and JSON metadata writer
"""
import hashlib
import json
import math
import os
import platform
import sys

import numpy as np
from scipy import integrate, optimize, special

from mcpricing.workbench import asian_cases
from mcpricing.workbench_common import recorded_command

GL12_X, GL12_W = np.polynomial.legendre.leggauss(12)
GL64_X, GL64_W = np.polynomial.legendre.leggauss(64)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def save_result(path, stage, tracked_files, body, extra_meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meta = dict(
        stage=stage, command=recorded_command(), python=sys.version.split()[0],
        platform=platform.platform(), numpy=np.__version__,
        source_hashes={p: sha256(p) for p in tracked_files},
    )
    if extra_meta:
        meta.update(extra_meta)
    payload = dict(metadata=meta, **body)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def indep_riccati(model, s, w, tau, max_sub=64):
    """Single-interval affine Heston coefficients (C, D) via pole-free exponential form."""
    kappa, theta, xi, rho = model.kappa, model.theta, model.xi, model.rho
    beta = kappa - rho * xi * s
    alpha = 0.5 * s * (s - 1.0)
    gamma = np.sqrt(beta * beta - 2.0 * xi * xi * alpha)
    if gamma.real < 0:
        gamma = -gamma
    n_sub = 1 if w == 0.0 else min(max_sub, max(1, int(math.ceil(abs(gamma) * tau))))
    dt = tau / n_sub
    C, D = 0.0 + 0.0j, complex(w)
    for _ in range(n_sub):
        if abs(gamma) < 1e-12:
            A_val = 1.0 + 0.5 * (beta - xi * xi * D) * dt
            D = (D * (2.0 - beta * dt) + 2.0 * alpha * dt) / (2.0 * A_val)
            C += (model.rate - model.dividend) * s * dt + kappa * theta * (
                (beta / (xi * xi)) * dt - (2.0 / (xi * xi)) * np.log(A_val)
            )
        else:
            e, ome = np.exp(-gamma * dt), -np.expm1(-gamma * dt)
            A_val = 0.5 * (1.0 + e) + 0.5 * ((beta - xi * xi * D) / gamma) * ome
            D = (D * (gamma * (1.0 + e) - beta * ome) + 2.0 * alpha * ome) / (2.0 * gamma * A_val)
            C += (model.rate - model.dividend) * s * dt + kappa * theta * (
                ((beta - gamma) / (xi * xi)) * dt - (2.0 / (xi * xi)) * np.log(A_val)
            )
    return C, D


def indep_log_geom_cf(model, fixing_times, s):
    gaps = np.diff(fixing_times, prepend=0.0)
    m = len(gaps)
    C, D = 0.0 + 0.0j, 0.0 + 0.0j
    for k in range(m - 1, -1, -1):
        dC, D = indep_riccati(model, s * (m - k) / m, D, float(gaps[k]))
        C += dC
    return np.exp(C + D * model.v0)


def indep_heston_put_quad(model, fixing_times, strike):
    """Independent Lewis integral via scipy.integrate.quad."""
    k = math.log(strike / model.spot)
    front = math.sqrt(model.spot * strike) / math.pi
    disc = math.exp(-model.rate * float(fixing_times[-1]))

    def f_p(u):
        return (np.exp(-1j * u * k) * indep_log_geom_cf(model, fixing_times, 0.5 + 1j * u) / (u * u + 0.25)).real

    def f_d(u):
        val = np.exp(-1j * u * k) * indep_log_geom_cf(model, fixing_times, 0.5 + 1j * u) / (u * u + 0.25)
        return ((0.5 + 1j * u) * val).real

    vp, ep = integrate.quad(f_p, 0.0, np.inf, epsabs=1e-12, epsrel=1e-11, limit=250)
    vd, ed = integrate.quad(f_d, 0.0, np.inf, epsabs=1e-12, epsrel=1e-11, limit=250)
    return disc * (strike - front * vp), -disc * front * vd / model.spot, ep, ed


def euler_heston_batches(model, fixing_times, *, n_pairs, steps_per_gap, seed, batch_size=5000, t0_fixing=False):
    """Yield (A, G) of shape (2, b) for antithetic pairs under full-truncation Euler."""
    rng = np.random.default_rng(seed)
    gaps = np.diff(fixing_times, prepend=0.0)
    m_tot = len(gaps) + (1 if t0_fixing else 0)
    carry, kappa, theta, xi, rho = model.rate - model.dividend, model.kappa, model.theta, model.xi, model.rho
    rho_bar = math.sqrt(1.0 - rho * rho)
    rem = n_pairs
    while rem > 0:
        b = min(batch_size, rem)
        rem -= b
        x = np.full((2, b), math.log(model.spot))
        v = np.full((2, b), float(model.v0))
        sum_s = np.full((2, b), model.spot if t0_fixing else 0.0)
        sum_x = np.full((2, b), math.log(model.spot) if t0_fixing else 0.0)
        for g, n_sub in zip(gaps, steps_per_gap):
            dt, sqdt = float(g) / n_sub, math.sqrt(float(g) / n_sub)
            for _ in range(n_sub):
                z1, z2 = rng.standard_normal(b), rng.standard_normal(b)
                w1 = np.stack([z1, -z1], axis=0)
                w2 = rho * w1 + rho_bar * np.stack([z2, -z2], axis=0)
                vp = np.maximum(v, 0.0)
                sqv = np.sqrt(vp)
                x += (carry - 0.5 * vp) * dt + sqv * sqdt * w1
                v += kappa * (theta - vp) * dt + xi * sqv * sqdt * w2
            sum_s += np.exp(x)
            sum_x += x
        yield sum_s / m_tot, np.exp(sum_x / m_tot)


def exact_smooth_val(spot, strike, means_1d, sds_1d, z_1d):
    """Exact single-path E[(A - K)^+ 1{G < K} | Z_perp] via brentq + 64-pt GL."""
    m = len(means_1d)
    w = np.arange(m, 0, -1, dtype=float) / m
    s = math.sqrt(float(np.sum((w * sds_1d) ** 2)))
    centre = float(np.sum(w * means_1d)) + math.log(spot / strike)
    if s == 0.0:
        logs = np.cumsum(means_1d + sds_1d * z_1d)
        A, G = spot * float(np.mean(np.exp(logs))), spot * math.exp(float(np.mean(logs)))
        return max(A - strike, 0.0) if G < strike else 0.0
    if m == 1:
        return 0.0
    e = w * sds_1d / s
    alpha = np.cumsum(means_1d + sds_1d * (z_1d - e * float(np.dot(e, z_1d)))) + math.log(spot / strike)
    beta = np.cumsum(sds_1d * e)
    xg = -centre / s
    if float(np.mean(np.exp(alpha + beta * xg))) <= 1.0 + 1e-15:
        return 0.0
    lo = xg - 1.0
    while float(np.mean(np.exp(alpha + beta * lo))) > 1.0:
        lo -= max(1.0, xg - lo)
    xa = optimize.brentq(lambda x: float(np.mean(np.exp(alpha + beta * x))) - 1.0, lo, xg, xtol=1e-14)
    a_int, b_int = max(xa, -12.0), min(xg, 12.0)
    if b_int <= a_int:
        return 0.0
    half, mid = 0.5 * (b_int - a_int), 0.5 * (b_int + a_int)
    xs = mid + half * GL64_X
    vals = (np.mean(np.exp(alpha[:, None] + beta[:, None] * xs[None, :]), axis=0) - 1.0) * np.exp(-0.5 * xs * xs)
    return strike * half * float(np.dot(GL64_W, vals)) / math.sqrt(2.0 * math.pi)


def fast_indep_smooth(spot, strike, means, sds, z):
    """Vectorized independent smoothed remainder (12-pt GL)."""
    m = len(means)
    w = (np.arange(m, 0, -1, dtype=float) / m)[:, None]
    s = np.sqrt(np.sum((w * sds) ** 2, axis=0))
    centre = np.sum(w * means, axis=0) + math.log(spot / strike)
    out = np.zeros(means.shape[1], dtype=float)
    flat = np.abs(centre) > 38.0 * s
    if np.any(flat):
        logs = np.cumsum(means[:, flat] + sds[:, flat] * z[:, flat], axis=0)
        A, G = spot * np.exp(logs).mean(axis=0), spot * np.exp(logs.mean(axis=0))
        out[flat] = np.where(G < strike, np.maximum(A - strike, 0.0), 0.0)
    live = np.flatnonzero(~flat)
    if not len(live):
        return out
    mu_l, sd_l, z_l, s_l, c_l = means[:, live], sds[:, live], z[:, live], s[live], centre[live]
    e = w * sd_l / s_l
    b = np.cumsum(mu_l + sd_l * (z_l - e * np.sum(e * z_l, axis=0)), axis=0) + math.log(spot / strike)
    wk = np.cumsum(sd_l * e, axis=0)
    xg = -c_l / s_l
    xa = xg.copy()
    for _ in range(40):
        st = np.exp(b + wk * xa)
        avg = st.mean(axis=0)
        xa -= np.log(avg) * avg / (wk * st).mean(axis=0)
        if np.max(avg) < 1.0 + 1e-12:
            break
    half = 0.5 * (xg - xa)
    tot = np.zeros_like(half)
    for node, wt in zip(GL12_X, GL12_W):
        xv = xa + half * (1.0 + node)
        tot += wt * (np.exp(b + wk * xv).mean(axis=0) - 1.0) * np.exp(-0.5 * xv * xv)
    out[live] = strike * half * tot / math.sqrt(2.0 * math.pi)
    return out


def build_gbm_grid():
    """Fixed 26-case stress grid for GBM Asian pricers."""
    grid = [
        dict(id=f"wb-{c['case_id']}", spot=c["model"]["spot"], rate=c["model"]["rate"],
             div=c["model"]["dividend"], vol=c["model"]["volatility"], strike=c["strike"],
             ft=tuple(d / 365.0 for d in c["fixing_days"]))
        for c in asian_cases()
    ]
    m12 = tuple(k / 12.0 for k in range(1, 13))
    extra = [
        *((f"vol-{s:.2f}", 100.0, 0.03, 0.0, s, 100.0, m12) for s in (0.02, 0.05, 0.50, 1.00)),
        ("mat-1w-m5", 100.0, 0.03, 0.0, 0.25, 100.0, tuple((7.0 / 365.0) * k / 5.0 for k in range(1, 6))),
        ("mat-1m-m4", 100.0, 0.03, 0.0, 0.25, 100.0, tuple((1.0 / 12.0) * k / 4.0 for k in range(1, 5))),
        ("mat-5y-m20", 100.0, 0.03, 0.0, 0.25, 100.0, tuple(5.0 * k / 20.0 for k in range(1, 21))),
        ("mat-5y-vol1-m2", 100.0, 0.03, 0.0, 1.0, 100.0, (2.5, 5.0)),
        ("fix-2", 100.0, 0.03, 0.0, 0.2, 100.0, (0.5, 1.0)),
        ("fix-252", 100.0, 0.03, 0.0, 0.2, 100.0, tuple(k / 252.0 for k in range(1, 253))),
        ("uneven-1d-1y", 100.0, 0.03, 0.0, 0.2, 100.0, (1.0 / 365.0, 1.0)),
        ("uneven-1d-2d-1y", 100.0, 0.03, 0.0, 0.2, 100.0, (1.0 / 365.0, 2.0 / 365.0, 1.0)),
        ("uneven-mid-1d-gap", 100.0, 0.03, 0.0, 0.2, 100.0, (0.5, 0.5 + 1.0 / 365.0, 1.0)),
        ("strike-far-otm-55", 100.0, 0.03, 0.0, 0.2, 55.0, m12),
        ("strike-far-itm-160", 100.0, 0.03, 0.0, 0.2, 160.0, m12),
        ("strike-far-otm-40-hi", 100.0, 0.03, 0.0, 0.5, 40.0, m12),
        ("strike-far-itm-200-hi", 100.0, 0.03, 0.0, 0.5, 200.0, m12),
        ("neg-rate-m05", 100.0, -0.05, 0.0, 0.25, 100.0, m12),
        ("large-div-15", 100.0, 0.02, 0.15, 0.25, 90.0, m12),
        ("neg-r-large-q-3y", 100.0, -0.03, 0.10, 0.30, 80.0, tuple(3.0 * k / 12.0 for k in range(1, 13))),
    ]
    for cid, S0, r, q, sig, K, ft in extra:
        grid.append(dict(id=cid, spot=S0, rate=r, div=q, vol=sig, strike=K, ft=ft))
    return grid
