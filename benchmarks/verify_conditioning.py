"""Stage 6: independent verification of mcpricing/conditioning.py.

Checks (without reusing conditioning.py internals):
  1. gbm_known_part against independent formula and 2D Gauss-Hermite integration (m=2).
  2. heston_known_part at negative AND positive correlation, long maturities, high
     vol-of-vol, far strikes, and moments close to / past exploding, against:
       (a) independent pole-free Riccati + scipy.integrate.quad on a different contour,
       (b) brute-force fine-step full-truncation Euler MC.
  3. smoothed_remainder with m = 1, 2, 12 fixings against independent exact closed-form
     conditional expectation (brentq root + scipy.special.ndtr), including wide bands
     (high vol / long maturity) and flat (zero-variance) paths.
  4. predicted_gains (constants, powers, relative error scaling) against our independent
     cumulant formula AND fresh GBM MC simulations across schedules (2, 4, 12, 52, uneven),
     strikes (-2sd, -1sd, ATM, +1sd, +2sd), nonzero rate and dividend, and vol sweeps.
"""
from dataclasses import asdict
import hashlib
import json
import math
import os
import platform
import sys
from types import SimpleNamespace

import numpy as np
from scipy import integrate, optimize, special

from mcpricing.conditioning import (
    gbm_known_part,
    heston_known_part,
    predicted_gains,
    smoothed_remainder,
)
from mcpricing.heston import Heston


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Independent GBM known part + 2D Gauss-Hermite check for m=2
# ---------------------------------------------------------------------------

def indep_gbm_known_part_2d(spot, rate, div, vol, t1, t2, strike, n_gh=96):
    """Exact 2D Gauss-Hermite integration of e^{-rT} E[(K - A) 1{G < K}] for m=2."""
    x, w = np.polynomial.hermite.hermgauss(n_gh)
    z = math.sqrt(2.0) * x
    w = w / math.sqrt(math.pi)
    carry = rate - div
    dt1, dt2 = t1, t2 - t1
    r1 = (carry - 0.5 * vol * vol) * dt1 + vol * math.sqrt(dt1) * z[:, None]
    r2 = (carry - 0.5 * vol * vol) * dt2 + vol * math.sqrt(dt2) * z[None, :]
    log_s1 = math.log(spot) + r1
    log_s2 = log_s1 + r2
    G = np.exp(0.5 * (log_s1 + log_s2))
    A = 0.5 * (np.exp(log_s1) + np.exp(log_s2))
    # Smooth along z2 for each z1 by integrating analytically over z2 < z2_cut(z1)!
    # G < K <=> 0.5*(2*log_s1 + r2) < log K <=> r2 < 2*(log K - log_s1)
    # Using exact 1D inner integral avoids discontinuity in Gauss-Hermite!
    s2 = vol * math.sqrt(dt2)
    m2 = (carry - 0.5 * vol * vol) * dt2
    log_k = math.log(strike)
    z2_cut = (2.0 * (log_k - log_s1[:, 0]) - m2) / s2
    p_below = special.ndtr(z2_cut)
    # E[S2 1{Z2 < z2_cut} | S1] = S1 * exp(carry*dt2) * Phi(z2_cut - s2)
    s1_vec = np.exp(log_s1[:, 0])
    e_s2_below = s1_vec * math.exp(carry * dt2) * special.ndtr(z2_cut - s2)
    inner = (strike - 0.5 * s1_vec) * p_below - 0.5 * e_s2_below
    return math.exp(-rate * t2) * float(np.dot(w, inner))


# ---------------------------------------------------------------------------
# 2. Independent Heston known part (pole-free Riccati + quad on shifted contour)
# ---------------------------------------------------------------------------

def _indep_riccati(model, s, w, tau):
    kappa, theta, xi, rho = model.kappa, model.theta, model.xi, model.rho
    beta = kappa - rho * xi * s
    alpha = 0.5 * s * (s - 1.0)
    disc = beta * beta - 2.0 * xi * xi * alpha
    gamma = np.sqrt(disc)
    if gamma.real < 0:
        gamma = -gamma
    if w == 0.0:
        n_sub = 1
    else:
        n_sub = min(32, max(1, int(math.ceil(abs(gamma) * tau / 1.0))))
    dt = tau / n_sub
    C_tot = 0.0 + 0.0j
    D = complex(w)
    for _ in range(n_sub):
        if abs(gamma) < 1e-12:
            A_val = 1.0 + 0.5 * (beta - xi * xi * D) * dt
            num = D * (2.0 - beta * dt) + 2.0 * alpha * dt
            D = num / (2.0 * A_val)
            C_tot += (model.rate - model.dividend) * s * dt + kappa * theta * (
                (beta / (xi * xi)) * dt - (2.0 / (xi * xi)) * np.log(A_val)
            )
        else:
            e = np.exp(-gamma * dt)
            ome = -np.expm1(-gamma * dt)
            A_val = 0.5 * (1.0 + e) + 0.5 * ((beta - xi * xi * D) / gamma) * ome
            num = D * (gamma * (1.0 + e) - beta * ome) + 2.0 * alpha * ome
            D = num / (2.0 * gamma * A_val)
            C_tot += (model.rate - model.dividend) * s * dt + kappa * theta * (
                ((beta - gamma) / (xi * xi)) * dt - (2.0 / (xi * xi)) * np.log(A_val)
            )
    return C_tot, D


def indep_joint_transform_scalar(model, fixing_times, z):
    """Independent scalar evaluation of E[(G/S0)^z] and mean_j E[(S_j/S0)(G/S0)^z]."""
    gaps = np.diff(fixing_times, prepend=0.0)
    m = len(gaps)
    # Plain transform
    C0, D0 = 0.0 + 0.0j, 0.0 + 0.0j
    for k in range(m - 1, -1, -1):
        dC, D0 = _indep_riccati(model, z * (m - k) / m, D0, float(gaps[k]))
        C0 += dC
    plain = np.exp(C0 + D0 * model.v0)

    # Each S_j term independently (no shared rows)
    stocks_sum = 0.0 + 0.0j
    for j in range(m):
        C, D = 0.0 + 0.0j, 0.0 + 0.0j
        for k in range(m - 1, -1, -1):
            a = z * (m - k) / m + (1.0 if k <= j else 0.0)
            dC, D = _indep_riccati(model, a, D, float(gaps[k]))
            C += dC
        stocks_sum += np.exp(C + D * model.v0)
    return plain, stocks_sum / m


def indep_heston_known_part_quad(model, fixing_times, strike, contour_c=None):
    """Independent contour integral for e^{-rT} E[(K - A) 1{G < K}] via scipy.quad.

    Uses a DIFFERENT contour shift c (default +0.25 if rho<=0 else -0.25) to verify
    contour invariance and pole sign independently of conditioning.py (which uses +/-0.5).
    """
    if contour_c is None:
        contour_c = 0.25 if model.rho <= 0 else -0.25
    k = math.log(strike / model.spot)
    T = float(fixing_times[-1])
    discount = math.exp(-model.rate * T)

    def integrand(u):
        z = contour_c + 1j * u
        plain, stocks = indep_joint_transform_scalar(model, fixing_times, z)
        return (np.exp(-z * k) / z * (strike * plain - model.spot * stocks)).real / math.pi

    val, err = integrate.quad(integrand, 0.0, np.inf, epsabs=1e-11, epsrel=1e-10, limit=300)
    if contour_c > 0:
        fwd = model.spot * float(np.mean(np.exp((model.rate - model.dividend) * np.asarray(fixing_times))))
        ans = strike - fwd - val
    else:
        ans = -val
    return discount * ans, discount * err


def indep_heston_known_part_mc(model, fixing_times, strike, *, n_pairs=30000, substeps_per_year=1000, seed=20261226):
    """Brute-force fine-step full-truncation Euler MC of e^{-rT} E[(K - A) 1{G < K}]."""
    rng = np.random.default_rng(seed)
    gaps = np.diff(fixing_times, prepend=0.0)
    m = len(gaps)
    T = float(fixing_times[-1])
    discount = math.exp(-model.rate * T)
    carry = model.rate - model.dividend
    kappa, theta, xi, rho = model.kappa, model.theta, model.xi, model.rho
    rho_bar = math.sqrt(1.0 - rho * rho)

    steps_per_gap = [max(20, int(math.ceil(g * substeps_per_year))) for g in gaps]
    total_s = sum(steps_per_gap)
    if total_s > 3000:
        scale = 3000.0 / total_s
        steps_per_gap = [max(15, int(math.ceil(s * scale))) for s in steps_per_gap]

    batch_size = 5000
    pair_means = []
    rem = n_pairs
    while rem > 0:
        b = min(batch_size, rem)
        rem -= b
        x = np.full((2, b), math.log(model.spot), dtype=np.float64)
        v = np.full((2, b), float(model.v0), dtype=np.float64)
        sum_x = np.zeros((2, b), dtype=np.float64)
        sum_s = np.zeros((2, b), dtype=np.float64)
        for g, n_sub in zip(gaps, steps_per_gap):
            dt = float(g) / n_sub
            sqdt = math.sqrt(dt)
            for _ in range(n_sub):
                z1 = rng.standard_normal(b)
                z2 = rng.standard_normal(b)
                w1 = np.stack([z1, -z1], axis=0)
                w2 = rho * w1 + rho_bar * np.stack([z2, -z2], axis=0)
                v_pos = np.maximum(v, 0.0)
                sqv = np.sqrt(v_pos)
                x += (carry - 0.5 * v_pos) * dt + sqv * sqdt * w1
                v += kappa * (theta - v_pos) * dt + xi * sqv * sqdt * w2
            sum_x += x
            sum_s += np.exp(x)
        G = np.exp(sum_x / m)
        A = sum_s / m
        vals = discount * np.where(G < strike, strike - A, 0.0)
        pair_means.append(0.5 * (vals[0] + vals[1]))
    obs = np.concatenate(pair_means)
    return float(obs.mean()), float(obs.std(ddof=1) / math.sqrt(len(obs)))


def exact_explosion_time(model, a, b=0.0):
    """Exact single-interval Riccati explosion time T*(a, b) from our Section 1.3 derivation."""
    beta = model.kappa - model.rho * model.xi * a
    alpha0 = 0.5 * a * (a - 1.0)
    disc = beta * beta - 2.0 * model.xi * model.xi * alpha0
    p_shift = model.xi * model.xi * b - beta
    if disc < 0:
        rt = math.sqrt(-disc)
        return (2.0 / rt) * (0.5 * math.pi - math.atan(p_shift / rt))
    if disc == 0:
        return 2.0 / p_shift if p_shift > 0 else float("inf")
    rt = math.sqrt(disc)
    if p_shift > rt:
        return math.log((p_shift + rt) / (p_shift - rt)) / rt
    return float("inf")


# ---------------------------------------------------------------------------
# 3. Independent exact closed-form smoothed remainder (brentq + ndtr)
# ---------------------------------------------------------------------------

def indep_smoothed_remainder_exact(spot, strike, means, sds, normals):
    """Exact E[(A - K)^+ 1{G < K} | Z_perp] via brentq root + closed-form normal CDFs."""
    m, n_paths = means.shape
    w = np.arange(m, 0, -1, dtype=float) / m  # weights of returns in log G
    out = np.zeros(n_paths, dtype=float)
    log_sk = math.log(spot / strike)

    for p in range(n_paths):
        mu_p = means[:, p]
        sd_p = sds[:, p]
        z_p = normals[:, p]
        s_g = math.sqrt(float(np.sum((w * sd_p) ** 2)))
        m_g = float(np.sum(w * mu_p)) + log_sk
        if s_g == 0.0 or abs(m_g) > 38.0 * s_g:
            logs = np.cumsum(mu_p + sd_p * z_p)
            A_val = spot * float(np.mean(np.exp(logs)))
            G_val = spot * math.exp(float(np.mean(logs)))
            out[p] = max(A_val - strike, 0.0) if G_val < strike else 0.0
            continue
        if m == 1:
            out[p] = 0.0
            continue

        e_dir = (w * sd_p) / s_g
        z_perp = z_p - e_dir * float(np.dot(e_dir, z_p))
        b_vec = np.cumsum(mu_p + sd_p * z_perp) + log_sk
        wk = np.cumsum(sd_p * e_dir)
        x_g = -m_g / s_g

        def f(x):
            return float(np.mean(np.exp(b_vec + wk * x))) - 1.0

        f_xg = f(x_g)
        if f_xg <= 1e-15:
            out[p] = 0.0
            continue
        # Bracket x_a < x_g
        lo = x_g - 1.0
        while f(lo) > 0.0:
            lo -= max(1.0, x_g - lo)
        x_a = optimize.brentq(f, lo, x_g, xtol=1e-14, rtol=1e-14)
        # Exact analytical integral of (sum_k (K/m)*exp(b_k + w_k x) - K) * phi(x) over [x_a, x_g]
        # = K * [ (1/m) sum_k exp(b_k + 0.5 w_k^2) * (Phi(x_g - w_k) - Phi(x_a - w_k)) - (Phi(x_g) - Phi(x_a)) ]
        # Use log-space / difference of ndtr carefully to avoid cancellation when x_g, x_a far in tail
        term_k = 0.0
        for k in range(m):
            diff_cdf = special.ndtr(x_g - wk[k]) - special.ndtr(x_a - wk[k])
            if diff_cdf > 0:
                term_k += math.exp(b_vec[k] + 0.5 * wk[k] * wk[k]) * diff_cdf
        term_k /= m
        term_1 = special.ndtr(x_g) - special.ndtr(x_a)
        out[p] = strike * (term_k - term_1)
    return out


# ---------------------------------------------------------------------------
# 4. Independent leading-order predicted gains + fresh GBM MC simulator
# ---------------------------------------------------------------------------

def indep_asymptotic_gains(spot, rate, div, vol, fixing_times, strike):
    """Our independent Section 1.5 leading-order gain formulas (zero-carry analytical)."""
    times = np.asarray(fixing_times, dtype=float)
    m = len(times)
    T = float(times[-1])
    eps2 = vol * vol * T
    tau = times / T
    min_mat = np.minimum.outer(tau, tau)
    c_bar = min_mat.mean(axis=1)
    v0 = float(c_bar.mean())
    C = min_mat - c_bar[:, None] - c_bar[None, :] + v0
    alpha = (c_bar - v0) / math.sqrt(v0)
    Sigma_z = C - np.outer(alpha, alpha)
    M_perp = Sigma_z / (2.0 * m)
    a_alpha = float(np.dot(alpha, alpha)) / (2.0 * m)

    carry = rate - div
    mu_g = (carry - 0.5 * vol * vol) * float(times.mean())
    sd_g = vol * math.sqrt(v0 * T)
    x_g = (math.log(strike / spot) - mu_g) / sd_g

    Phi = float(special.ndtr(x_g))
    phi = math.exp(-0.5 * x_g * x_g) / math.sqrt(2.0 * math.pi)
    m1 = x_g * Phi + phi
    V0 = (x_g * x_g + 1.0) * Phi + x_g * phi - m1 * m1

    # Cumulants of Q_G = a_alpha * x_g^2 + L_perp * x_g + Q_perp (where A/G - 1 ~ eps^2 * Q)
    tr1 = float(np.trace(M_perp))
    M2 = M_perp @ M_perp
    M3 = M2 @ M_perp
    M4 = M3 @ M_perp
    k1 = a_alpha * x_g * x_g + tr1
    k2 = 2.0 * float(np.trace(M2)) + (x_g * x_g / (m * m)) * float(alpha @ Sigma_z @ alpha)
    k3 = 8.0 * float(np.trace(M3)) + (3.0 * x_g * x_g / (m ** 3)) * float(alpha @ (Sigma_z @ Sigma_z) @ alpha)
    k4 = 48.0 * float(np.trace(M4)) + (12.0 * x_g * x_g / (m ** 4)) * float(alpha @ (Sigma_z @ Sigma_z @ Sigma_z) @ alpha)

    EQ3 = k1 ** 3 + 3.0 * k1 * k2 + k3
    VarQ2 = k4 + 4.0 * k3 * k1 + 2.0 * k2 * k2 + 4.0 * k2 * k1 * k1

    # Optimal geometric CV constant from Section 1.5
    v_perp = 2.0 * float(np.trace(M2))
    v_L = float(alpha @ Sigma_z @ alpha) / (m * m)
    e_x2_ind = Phi - x_g * phi
    e_x4_ind = 3.0 * Phi - (x_g ** 3 + 3.0 * x_g) * phi
    e_var_cond = v_perp * Phi + v_L * e_x2_ind
    e_mean_cond = tr1 * Phi + a_alpha * e_x2_ind
    e_mean_cond_sq = tr1 * tr1 * Phi + 2.0 * tr1 * a_alpha * e_x2_ind + a_alpha * a_alpha * e_x4_ind
    var_Q_ind = e_var_cond + (e_mean_cond_sq - e_mean_cond * e_mean_cond)
    cov_Q_ind_put = tr1 * m1 * (1.0 - Phi) + a_alpha * ((x_g * Phi + 2.0 * phi) - m1 * e_x2_ind)
    var_cv_coeff = var_Q_ind - (cov_Q_ind_put ** 2) / V0

    gain_cv = (v0 * V0 / var_cv_coeff) / eps2
    gain_split = (3.0 * (v0 ** 1.5) * V0 / (phi * EQ3)) / (eps2 ** 1.5)
    gain_smooth = (4.0 * (v0 ** 2) * V0 / (phi * phi * VarQ2)) / (eps2 ** 2)
    return gain_cv, gain_split, gain_smooth


def simulate_gbm_gains(spot, rate, div, vol, fixing_times, strike, *, n_paths=200000, seed=12345):
    """Independent GBM simulation measuring empirical variance ratios for crude, CV, split, smoothed split."""
    rng = np.random.default_rng(seed)
    times = np.asarray(fixing_times, dtype=float)
    gaps = np.diff(times, prepend=0.0)
    m = len(gaps)
    carry = rate - div
    drifts = (carry - 0.5 * vol * vol) * gaps
    sds = vol * np.sqrt(gaps)

    # Accumulate sufficient stats in batches (memory < 50 MB)
    batch = 25000
    n_batches = n_paths // batch
    sums = np.zeros(5, dtype=float)     # crude, geom, split_rem, smooth_rem, ...
    # Track exact online sums of squares / cross products for crude, geom, split, smooth
    # Use Welford-like batch accumulation via raw moments around first-batch mean
    all_crude = np.empty(n_batches * batch, dtype=np.float64)
    all_geom = np.empty(n_batches * batch, dtype=np.float64)
    all_split = np.empty(n_batches * batch, dtype=np.float64)
    all_smooth = np.empty(n_batches * batch, dtype=np.float64)

    for b_idx in range(n_batches):
        i0, i1 = b_idx * batch, (b_idx + 1) * batch
        z = rng.standard_normal((m, batch))
        logs = np.cumsum(drifts[:, None] + sds[:, None] * z, axis=0)
        A = spot * np.exp(logs).mean(axis=0)
        G = spot * np.exp(logs.mean(axis=0))
        crude = np.maximum(strike - A, 0.0)
        geom = np.maximum(strike - G, 0.0)
        rem_split = np.where(G < strike, np.maximum(A - strike, 0.0), 0.0)

        # Independent smoothed remainder (Newton on log A(x) + 12-pt Gauss-Legendre)
        means_b = np.broadcast_to(drifts[:, None], (m, batch))
        sds_b = np.broadcast_to(sds[:, None], (m, batch))
        rem_smooth = _fast_indep_smooth(spot, strike, means_b, sds_b, z)

        all_crude[i0:i1] = crude
        all_geom[i0:i1] = geom
        all_split[i0:i1] = rem_split
        all_smooth[i0:i1] = rem_smooth

    v_crude = float(np.var(all_crude, ddof=1))
    v_geom = float(np.var(all_geom, ddof=1))
    cov_cg = float(np.cov(all_crude, all_geom, ddof=1)[0, 1])
    v_cv = v_crude - (cov_cg * cov_cg) / v_geom if v_geom > 0 else float("nan")
    v_split = float(np.var(all_split, ddof=1))
    v_smooth = float(np.var(all_smooth, ddof=1))

    g_cv = v_crude / v_cv if v_cv > 0 else float("inf")
    g_split = v_crude / v_split if v_split > 0 else float("inf")
    g_smooth = v_crude / v_smooth if v_smooth > 0 else float("inf")
    return dict(
        v_crude=v_crude, v_cv=v_cv, v_split=v_split, v_smooth=v_smooth,
        gain_cv=g_cv, gain_split=g_split, gain_smooth=g_smooth,
        mean_split_rem=float(all_split.mean()),
        mean_smooth_rem=float(all_smooth.mean()),
    )


_GL12_X, _GL12_W = np.polynomial.legendre.leggauss(12)


def _fast_indep_smooth(spot, strike, means, sds, z):
    """Vectorized independent smoothed remainder (12-pt GL, separate from conditioning.py)."""
    m = len(means)
    w = (np.arange(m, 0, -1, dtype=float) / m)[:, None]
    s = np.sqrt(np.sum((w * sds) ** 2, axis=0))
    centre = np.sum(w * means, axis=0) + math.log(spot / strike)
    out = np.zeros(means.shape[1], dtype=float)
    flat = np.abs(centre) > 38.0 * s
    if np.any(flat):
        logs = np.cumsum(means[:, flat] + sds[:, flat] * z[:, flat], axis=0)
        A = spot * np.exp(logs).mean(axis=0)
        G = spot * np.exp(logs.mean(axis=0))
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
    for node, weight in zip(_GL12_X, _GL12_W):
        x = xa + half * (1.0 + node)
        tot += weight * (np.exp(b + wk * x).mean(axis=0) - 1.0) * np.exp(-0.5 * x * x)
    out[live] = strike * half * tot / math.sqrt(2.0 * math.pi)
    return out


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def main():
    os.makedirs("results/verify-references-v1", exist_ok=True)
    report = {}

    # === PART A: gbm_known_part vs 2D exact integral ===
    print("=== PART A: gbm_known_part vs 2D Gauss-Hermite (m=2) ===")
    part_a = []
    for label, (S0, r, q, sig, t1, t2, K) in [
        ("atm-eq", (100.0, 0.03, 0.0, 0.2, 0.5, 1.0, 100.0)),
        ("otm-uneven", (100.0, 0.05, 0.02, 0.4, 1.0/365.0, 1.0, 80.0)),
        ("itm-neg-r", (100.0, -0.02, 0.06, 0.6, 0.25, 3.0, 130.0)),
        ("high-vol-5y", (100.0, 0.04, 0.01, 1.0, 2.5, 5.0, 100.0)),
    ]:
        mod = SimpleNamespace(spot=S0, rate=r, dividend=q, volatility=sig)
        con = SimpleNamespace(strike=K, fixing_times=(t1, t2), maturity=t2)
        v_code = gbm_known_part(mod, con)
        v_ref = indep_gbm_known_part_2d(S0, r, q, sig, t1, t2, K)
        diff = abs(v_code - v_ref)
        part_a.append(dict(id=label, code=v_code, ref=v_ref, abs_diff=diff))
        print(f"  {label:14s}: code={v_code:12.8f}, ref={v_ref:12.8f}, diff={diff:.3e}")
    report["gbm_known_part"] = part_a

    # === PART B: heston_known_part (neg/pos rho, hard params, near-explosion) ===
    print("\n=== PART B: heston_known_part vs independent quad (different contour) + MC ===")
    m12 = tuple(k / 12.0 for k in range(1, 13))
    m4 = (0.25, 0.5, 0.75, 1.0)
    m4_5y = (1.25, 2.5, 3.75, 5.0)
    m4_10y = (2.5, 5.0, 7.5, 10.0)
    # Near-explosion case: rho=+0.7, kappa=1.0, xi=1.2 => check T*(1.5) and T*(-0.5)!
    # For rho=-0.7, c=+0.5, max order is a=1.5. Pick xi large enough that T*(1.5) is close to T!
    # For rho=-0.2, kappa=0.5, xi=1.2, a=1.5: beta = 0.5 + 0.2*1.2*1.5 = 0.86, disc = 0.86^2 - 1.44*0.75 = 0.7396 - 1.08 = -0.3404
    # T*(1.5) = (2/sqrt(0.3404))*(pi/2 + atan(0.86/sqrt(0.3404))) = 3.428*(1.571+0.975) = 8.73 yr!
    # At T=8.5 yr, a=1.5 is within 2.6% of exploding!
    m_near_exp_neg = Heston(100.0, 0.03, 0.0, 0.04, 0.5, 0.04, 1.2, -0.2)
    t_star_neg = exact_explosion_time(m_near_exp_neg, 1.5, 0.0)
    # Positive rho near-explosion: rho=+0.5, c=-0.5, order a=-0.5 -> a(a-1)=0.75, beta = kappa + 0.5*rho*xi
    # Actually for rho=+0.5, a=-0.5 has beta = kappa + 0.25*xi > 0; take kappa=0.3, xi=1.4, rho=+0.2 -> beta=0.44, disc=0.1936-1.47=-1.2764
    # T*(-0.5) = (2/1.1298)*(1.571 + atan(0.44/1.1298)) = 1.77*(1.571+0.371) = 3.44 yr!
    m_near_exp_pos = Heston(100.0, 0.03, 0.0, 0.04, 0.3, 0.04, 1.4, 0.2)
    t_star_pos = exact_explosion_time(m_near_exp_pos, -0.5, 0.0)
    print(f"  Near-explosion probe (rho=-0.2, a=1.5): T*={t_star_neg:.4f} yr")
    print(f"  Near-explosion probe (rho=+0.2, a=-0.5): T*={t_star_pos:.4f} yr")

    heston_cases = [
        dict(id="neg-rho-std-m12", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), ft=m12, K=100.0, c_alt=0.25, do_mc=True),
        dict(id="pos-rho-m12", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, 0.7), ft=m12, K=100.0, c_alt=-0.25, do_mc=True),
        dict(id="pos-rho-m4-otm", model=Heston(100, 0.03, 0.01, 0.05, 1.5, 0.05, 0.6, 0.6), ft=m4, K=85.0, c_alt=-0.25, do_mc=True),
        dict(id="neg-rho-high-xi-feller-viol", model=Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.0, -0.8), ft=m4, K=100.0, c_alt=0.25, do_mc=True),
        dict(id="neg-rho-long-5y", model=Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8), ft=m4_5y, K=100.0, c_alt=0.25, do_mc=False),
        dict(id="neg-rho-long-10y", model=Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8), ft=m4_10y, K=110.0, c_alt=0.25, do_mc=False),
        dict(id="far-otm-K50-neg-rho", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7), ft=m4, K=50.0, c_alt=-0.5, do_mc=False),
        dict(id="far-itm-K180-neg-rho", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7), ft=m4, K=180.0, c_alt=0.25, do_mc=False),
        dict(id="far-otm-K50-pos-rho", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, 0.7), ft=m4, K=50.0, c_alt=-0.25, do_mc=False),
        dict(id="far-itm-K180-pos-rho", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, 0.7), ft=m4, K=180.0, c_alt=-0.25, do_mc=False),
        dict(id="near-explode-neg-rho-m1", model=m_near_exp_neg, ft=(0.98 * t_star_neg,), K=100.0, c_alt=0.25, do_mc=False),
        dict(id="near-explode-pos-rho-m1", model=m_near_exp_pos, ft=(0.98 * t_star_pos,), K=100.0, c_alt=-0.25, do_mc=False),
        dict(id="past-explode-neg-rho-m1", model=m_near_exp_neg, ft=(1.05 * t_star_neg,), K=100.0, c_alt=0.25, do_mc=False),
        dict(id="past-explode-pos-rho-m1", model=m_near_exp_pos, ft=(1.05 * t_star_pos,), K=100.0, c_alt=-0.25, do_mc=False),
    ]
    part_b = []
    for hc in heston_cases:
        con = SimpleNamespace(strike=hc["K"], fixing_times=hc["ft"], maturity=hc["ft"][-1])
        rec = dict(id=hc["id"], rho=hc["model"].rho, K=hc["K"], T=hc["ft"][-1], m=len(hc["ft"]), c_alt=hc["c_alt"])
        try:
            v_code = heston_known_part(hc["model"], con)
            rec["code"] = v_code
            rec["code_error"] = None
        except Exception as exc:
            rec["code"] = None
            rec["code_error"] = f"{type(exc).__name__}: {exc}"

        if "past-explode" not in hc["id"]:
            v_quad, q_err = indep_heston_known_part_quad(hc["model"], hc["ft"], hc["K"], contour_c=hc["c_alt"])
            rec["quad_alt_contour"] = v_quad
            rec["quad_err"] = q_err
            if rec["code"] is not None:
                rec["abs_diff_quad"] = abs(rec["code"] - v_quad)
                rec["rel_diff_quad"] = abs(rec["code"] - v_quad) / max(abs(v_quad), 1e-15)
        if hc["do_mc"]:
            mc_m, mc_se = indep_heston_known_part_mc(hc["model"], hc["ft"], hc["K"])
            rec["mc_mean"] = mc_m
            rec["mc_se"] = mc_se
            if rec["code"] is not None:
                rec["mc_z"] = (mc_m - rec["code"]) / mc_se
        part_b.append(rec)
        c_str = f"{rec['code']:11.7f}" if rec["code"] is not None else f"{'RAISED':>11s}"
        q_str = f"{rec.get('abs_diff_quad', float('nan')):10.3e}" if "abs_diff_quad" in rec else f"{'n/a':>10s}"
        mc_str = f"MC={rec['mc_mean']:.4f}+/-{rec['mc_se']:.4f} (z={rec['mc_z']:+.2f})" if "mc_z" in rec else (rec["code_error"] or "")
        print(f"  {hc['id']:28s}: code={c_str} |diff_quad|={q_str} {mc_str}")
    report["heston_known_part"] = part_b

    # === PART C: smoothed_remainder with m = 1, 2, 12 fixings ===
    print("\n=== PART C: smoothed_remainder (m=1, 2, 12) vs independent exact closed-form ===")
    rng_s = np.random.default_rng(20261226)
    part_c = []
    for label, m_fix, sig, T, r, q, K in [
        ("m1-atm", 1, 0.2, 1.0, 0.03, 0.0, 100.0),
        ("m2-std", 2, 0.2, 1.0, 0.03, 0.0, 100.0),
        ("m2-high-vol-5y", 2, 1.0, 5.0, 0.03, 0.0, 100.0),
        ("m2-uneven-1d-1y", 2, 0.3, 1.0, 0.03, 0.0, 100.0),
        ("m12-std", 12, 0.2, 1.0, 0.03, 0.0, 100.0),
        ("m12-otm", 12, 0.2, 1.0, 0.03, 0.0, 85.0),
        ("m12-itm", 12, 0.2, 1.0, 0.03, 0.0, 115.0),
        ("m12-high-vol-5y", 12, 1.0, 5.0, 0.05, 0.0, 100.0),
        ("m12-large-carry", 12, 0.1, 3.0, 0.15, 0.0, 120.0),
    ]:
        n_test = 200
        if label == "m2-uneven-1d-1y":
            gaps = np.array([1.0 / 365.0, 364.0 / 365.0])
        else:
            gaps = np.full(m_fix, T / m_fix)
        means = np.repeat(((r - q - 0.5 * sig * sig) * gaps)[:, None], n_test, axis=1)
        sds = np.repeat((sig * np.sqrt(gaps))[:, None], n_test, axis=1)
        # Inject one flat (zero-sd) path on m12-std to test the zero-variance branch!
        if label == "m12-std":
            sds[:, 0] = 0.0
        normals = rng_s.standard_normal((m_fix, n_test))
        v_code = smoothed_remainder(100.0, K, means, sds, normals)
        v_exact = indep_smoothed_remainder_exact(100.0, K, means, sds, normals)
        abs_err = np.abs(v_code - v_exact)
        max_abs = float(abs_err.max())
        mean_diff = abs(float(v_code.mean() - v_exact.mean()))
        max_rel = float(np.max(abs_err / np.maximum(v_exact, 1e-12))) if np.any(v_exact > 1e-12) else 0.0
        part_c.append(dict(
            id=label, m=m_fix, sig=sig, T=T, K=K, n_paths=n_test,
            mean_code=float(v_code.mean()), mean_exact=float(v_exact.mean()),
            max_abs_err=max_abs, max_rel_err=max_rel, mean_abs_diff=mean_diff,
        ))
        print(f"  {label:18s}: mean_exact={v_exact.mean():10.6f}, max_abs={max_abs:.3e}, max_rel={max_rel:.3e}")
    report["smoothed_remainder"] = part_c

    # === PART D: predicted_gains on new schedules, strikes, carry, and vol sweeps ===
    print("\n=== PART D1: predicted_gains vs independent cumulant formula & GBM MC (new cases) ===")
    part_d1 = []
    # Fixed prespecified grid covering schedules (2, 4, 52, uneven), strikes (+/-1sd, +/-2sd), nonzero r, q
    new_cases = [
        ("m2-atm-r0", 0.0, 0.0, 0.2, (0.5, 1.0), 0.0),
        ("m4-atm-r0", 0.0, 0.0, 0.2, (0.25, 0.5, 0.75, 1.0), 0.0),
        ("m52-atm-r0", 0.0, 0.0, 0.2, tuple(k / 52.0 for k in range(1, 53)), 0.0),
        ("uneven-1d-1y", 0.0, 0.0, 0.2, (1.0 / 365.0, 1.0), 0.0),
        ("uneven-1m-2m-1y", 0.0, 0.0, 0.2, (1.0 / 12.0, 2.0 / 12.0, 1.0), 0.0),
        ("m12-strike-m2sd", 0.0, 0.0, 0.2, m12, -2.0),
        ("m12-strike-m1sd", 0.0, 0.0, 0.2, m12, -1.0),
        ("m12-strike-p1sd", 0.0, 0.0, 0.2, m12, +1.0),
        ("m12-strike-p2sd", 0.0, 0.0, 0.2, m12, +2.0),
        ("m12-r05-q0-sig20", 0.05, 0.0, 0.2, m12, 0.0),
        ("m12-r08-q0-sig05", 0.08, 0.0, 0.05, m12, 0.0),
        ("m12-r02-q08-sig10", 0.02, 0.08, 0.10, m12, 0.0),
        ("m12-neg-r-high-q", -0.02, 0.06, 0.15, m12, 0.0),
    ]
    print(f"  {'case':20s} {'K':>6s} | {'CV pred/sim':>18s} | {'Split pred/sim':>20s} | {'Smooth pred/sim':>22s}")
    for idx, (cid, r, q, sig, ft, z_k) in enumerate(new_cases):
        times = np.asarray(ft, dtype=float)
        sd_g = sig * math.sqrt(float(np.minimum.outer(times, times).mean()))
        mu_g = (r - q - 0.5 * sig * sig) * float(times.mean())
        K = 100.0 * math.exp(mu_g + sd_g * z_k)
        mod = SimpleNamespace(spot=100.0, rate=r, dividend=q, volatility=sig)
        con = SimpleNamespace(strike=K, fixing_times=ft, maturity=ft[-1])
        p_cv, p_sp, p_sm = predicted_gains(mod, con)
        i_cv, i_sp, i_sm = indep_asymptotic_gains(100.0, r, q, sig, ft, K)
        sim = simulate_gbm_gains(100.0, r, q, sig, ft, K, n_paths=150000, seed=50000 + idx)
        rec = dict(
            id=cid, r=r, q=q, sig=sig, m=len(ft), z_k=z_k, K=K,
            pred=dict(cv=p_cv, split=p_sp, smooth=p_sm),
            indep_zero_carry=dict(cv=i_cv, split=i_sp, smooth=i_sm),
            sim=dict(cv=sim["gain_cv"], split=sim["gain_split"], smooth=sim["gain_smooth"]),
            ratio_pred_to_sim=dict(
                cv=p_cv / sim["gain_cv"],
                split=p_sp / sim["gain_split"],
                smooth=p_sm / sim["gain_smooth"],
            ),
        )
        part_d1.append(rec)
        print(f"  {cid:20s} {K:6.2f} | {p_cv:8.1f}/{sim['gain_cv']:8.1f} | {p_sp:9.1f}/{sim['gain_split']:9.1f} | {p_sm:10.1f}/{sim['gain_smooth']:10.1f}")
    report["predicted_gains_new_cases"] = part_d1

    # Probe negative split gain under strong carry + tiny vol!
    mod_ext = SimpleNamespace(spot=100.0, rate=0.20, dividend=0.0, volatility=0.01)
    ft_5y = tuple(5.0 * k / 12.0 for k in range(1, 13))
    K_ext = 100.0 * math.exp((0.20 - 0.5 * 0.01**2) * float(np.mean(ft_5y)))
    ext_gains = predicted_gains(mod_ext, SimpleNamespace(strike=K_ext, fixing_times=ft_5y, maturity=5.0))
    print(f"\n  Extreme carry probe (r=0.20, T=5, sig=0.01, ATM): predicted_gains = {ext_gains}")
    report["extreme_carry_probe"] = dict(r=0.20, T=5.0, sig=0.01, K=K_ext, predicted_gains=list(ext_gains))

    # === PART D2: Volatility sweep for power laws and relative error scaling ===
    print("\n=== PART D2: Volatility sweep (powers & relative error scaling, m=4) ===")
    part_d2 = {}
    for sweep_id, r, q, z_k in [
        ("m4-atm-r0", 0.0, 0.0, 0.0),
        ("m4-p1sd-r0", 0.0, 0.0, +1.0),
        ("m4-m1sd-r0", 0.0, 0.0, -1.0),
        ("m4-atm-r05", 0.05, 0.0, 0.0),
    ]:
        rows_s = []
        vols = [0.05, 0.1, 0.2, 0.4, 0.8]
        print(f"  --- Sweep: {sweep_id} ---")
        for j, sig in enumerate(vols):
            times = np.asarray(m4, dtype=float)
            sd_g = sig * math.sqrt(float(np.minimum.outer(times, times).mean()))
            mu_g = (r - q - 0.5 * sig * sig) * float(times.mean())
            K = 100.0 * math.exp(mu_g + sd_g * z_k)
            mod = SimpleNamespace(spot=100.0, rate=r, dividend=q, volatility=sig)
            con = SimpleNamespace(strike=K, fixing_times=m4, maturity=1.0)
            p_cv, p_sp, p_sm = predicted_gains(mod, con)
            sim = simulate_gbm_gains(100.0, r, q, sig, m4, K, n_paths=150000, seed=70000 + j)
            rel_cv = (p_cv - sim["gain_cv"]) / sim["gain_cv"]
            rel_sp = (p_sp - sim["gain_split"]) / sim["gain_split"]
            rel_sm = (p_sm - sim["gain_smooth"]) / sim["gain_smooth"]
            rows_s.append(dict(
                vol=sig, K=K,
                pred=dict(cv=p_cv, split=p_sp, smooth=p_sm),
                sim=dict(cv=sim["gain_cv"], split=sim["gain_split"], smooth=sim["gain_smooth"]),
                rel_err=dict(cv=rel_cv, split=rel_sp, smooth=rel_sm),
            ))
            print(f"    sig={sig:4.2f}: CV={sim['gain_cv']:9.1f} (rel={rel_cv:+.3f}), "
                  f"Split={sim['gain_split']:10.1f} (rel={rel_sp:+.3f}), "
                  f"Smooth={sim['gain_smooth']:12.1f} (rel={rel_sm:+.3f})")
        # Fit empirical log-log slopes vs sigma^2 T on vols[0..3]
        x_log = np.log([v * v for v in vols[:4]])
        slopes = {
            k: float(np.polyfit(x_log, np.log([row["sim"][k] for row in rows_s[:4]]), 1)[0])
            for k in ("cv", "split", "smooth")
        }
        print(f"    Log-log slopes vs (sigma^2 T) on sig in [0.05..0.4]: {slopes}")
        part_d2[sweep_id] = dict(rows=rows_s, fitted_slopes=slopes)
    report["volatility_sweeps"] = part_d2

    out = dict(
        metadata=dict(
            stage="Stage 6: mcpricing/conditioning.py verification",
            command="benchmarks/verify_conditioning.py",
            python=sys.version.split()[0],
            platform=platform.platform(),
            numpy=np.__version__,
            source_hashes={
                "mcpricing/conditioning.py": _sha256("mcpricing/conditioning.py"),
                "mcpricing/heston.py": _sha256("mcpricing/heston.py"),
                "benchmarks/verify_conditioning.py": _sha256("benchmarks/verify_conditioning.py"),
            },
        ),
        results=report,
    )
    out_path = "results/verify-references-v1/stage6_conditioning.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
