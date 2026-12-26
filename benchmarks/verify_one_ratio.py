"""Numerical check and refutation probes for the one-ratio R^2, R^3, R^4 claim.

Let L = Var(log G) and V = sum_i w_i (log S_i - log G)^2, with R = sqrt(L) / E[V | G = K].
Tests:
  1. Basket of m = 2 and m = 10 exchangeable assets at fixed volatility sigma = 0.2
     as correlation rho -> 1 (confirming R^2, R^3, R^4 and exact constants).
  2. Counterexample A: L -> inf at fixed E[V | G=K] = 0.04 (proving exponents drop to R^0, R^1, R^2).
  3. Counterexample B: differing forwards (S1=100, S2=120) as rho -> 1 (R saturates, smooth -> inf).
  4. Counterexample C: unequal volatilities (sig1=0.15, sig2=0.35) as rho -> 1 (R saturates, smooth -> inf).
  5. Counterexample D: asset negatively correlated with log G (w=(0.7, 0.3), rho=-0.9): A(x) non-monotone.
"""
import hashlib
import json
import math
import os
import platform
import sys

import numpy as np
from scipy import special

_GL12_X, _GL12_W = np.polynomial.legendre.leggauss(12)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def basket_theory(spots, weights, vols, corr, strike, T=1.0, rate=0.0):
    """Exact L, E[V | G=K], R, and theoretical leading-order gains for a lognormal basket."""
    spots = np.asarray(spots, dtype=float)
    w = np.asarray(weights, dtype=float)
    vols = np.asarray(vols, dtype=float)
    corr = np.asarray(corr, dtype=float)
    Sigma = T * np.outer(vols, vols) * corr
    mu = np.log(spots) + (rate - 0.5 * vols * vols) * T

    mu_g = float(w @ mu)
    L = float(w @ Sigma @ w)
    sd_g = math.sqrt(L)
    x_g = (math.log(strike) - mu_g) / sd_g

    # Conditional law of X given Y = log G = mu_g + sd_g * x:
    # slope_i = Cov(X_i, Y) / L, so beta_i = Cov(X_i, Y) / sd_g = slope_i * sd_g
    cov_xy = Sigma @ w
    slope = cov_xy / L
    beta = cov_xy / sd_g
    Sigma_cond = Sigma - np.outer(cov_xy, cov_xy) / L
    # Weighted deviation Delta_i = X_i - Y: conditional mean offset at x_g
    offset = (mu - mu_g) + (slope - 1.0) * sd_g * x_g
    # Weighted quadratic form V = Delta^T diag(w) Delta; let W_half = diag(sqrt(w))
    sw = np.sqrt(w)
    A_mat = (sw[:, None] * Sigma_cond) * sw[None, :]
    mu_tilde = sw * offset

    # Exact cumulants of V given G = K
    k = []
    img = mu_tilde.copy()
    M_pow = A_mat.copy()
    for n in (1, 2, 3, 4):
        tr_n = float(np.trace(M_pow))
        quad_n = float(np.dot(mu_tilde, img))
        k.append((2 ** (n - 1)) * math.factorial(n - 1) * (tr_n + n * quad_n))
        img = A_mat @ img
        if n < 4:
            M_pow = M_pow @ A_mat

    EV = k[0]
    EV2 = k[1] + EV ** 2
    EV3 = k[2] + 3.0 * EV * k[1] + EV ** 3
    EV4 = k[3] + 4.0 * EV * k[2] + 3.0 * k[1] ** 2 + 6.0 * (EV ** 2) * k[1] + EV ** 4
    VarV2 = EV4 - EV2 ** 2

    R = sd_g / EV if EV > 0 else float("inf")

    # Exact crude put variance for G = K exp(sd_g * (x - x_g))
    Phi0 = float(special.ndtr(x_g))
    Phi1 = float(special.ndtr(x_g - sd_g))
    Phi2 = float(special.ndtr(x_g - 2.0 * sd_g))
    e1 = math.exp(0.5 * L - sd_g * x_g)
    e2 = math.exp(2.0 * L - 2.0 * sd_g * x_g)
    m1_g = strike * (Phi0 - e1 * Phi1)
    m2_g = (strike ** 2) * (Phi0 - 2.0 * e1 * Phi1 + e2 * Phi2)
    var_g = m2_g - m1_g * m1_g

    phi_xg = math.exp(-0.5 * x_g * x_g) / math.sqrt(2.0 * math.pi)
    f_G = phi_xg / (strike * sd_g)
    d2 = EV2 * (0.5 * strike) ** 2
    d3 = EV3 * (0.5 * strike) ** 3
    d4 = EV4 * (0.5 * strike) ** 4
    v_split = f_G * d3 / 3.0 - (f_G * d2 / 2.0) ** 2
    v_smooth = (0.5 * f_G) ** 2 * (d4 - d2 * d2)

    # CV theoretical variance via numerical integration over x
    z = np.linspace(-9.0, 9.0, 8001)
    dens = np.exp(-0.5 * z * z)
    dens /= dens.sum()
    G_z = np.exp(mu_g + sd_g * z)
    ctrl = np.maximum(strike - G_z, 0.0)
    off_z = (mu - mu_g)[:, None] + (slope - 1.0)[:, None] * sd_g * z[None, :]
    mt_z = sw[:, None] * off_z
    tr1, tr2 = float(np.trace(A_mat)), float(np.trace(A_mat @ A_mat))
    k1_z = tr1 + np.sum(mt_z * mt_z, axis=0)
    k2_z = 2.0 * (tr2 + 2.0 * np.sum(mt_z * (A_mat @ mt_z), axis=0))
    ev2_z = k2_z + k1_z * k1_z
    half = 0.5 * G_z * (G_z < strike)
    gap = half * k1_z
    avg = lambda a: float(dens @ a)
    cov = lambda a, b: avg(a * b) - avg(a) * avg(b)
    noise = avg(half * half * ev2_z) - avg(gap) ** 2
    tot = cov(ctrl, ctrl) - 2.0 * cov(ctrl, gap) + noise
    left = noise - cov(ctrl, gap) ** 2 / cov(ctrl, ctrl)

    return dict(
        L=L, sd_g=sd_g, x_g=x_g, EV_given_K=EV, R=R,
        min_beta=float(beta.min()),
        gamma3=EV3 / (EV ** 3) if EV > 0 else float("nan"),
        gamma4_var=VarV2 / (EV ** 4) if EV > 0 else float("nan"),
        pred_cv=tot / left if left > 0 else float("inf"),
        pred_split=tot / v_split if v_split > 0 else float("nan"),
        pred_smooth=tot / v_smooth if v_smooth > 0 else float("inf"),
        var_g_over_L=var_g / (strike * strike * L),
    )


def simulate_basket_gains(spots, weights, vols, corr, strike, T=1.0, rate=0.0, *, n_paths=200000, seed=2026):
    """Independent MC simulation of crude, geometric CV, split, and smoothed split for a basket."""
    rng = np.random.default_rng(seed)
    spots = np.asarray(spots, dtype=float)
    w = np.asarray(weights, dtype=float)
    vols = np.asarray(vols, dtype=float)
    corr = np.asarray(corr, dtype=float)
    m = len(spots)
    Sigma = T * np.outer(vols, vols) * corr
    mu = np.log(spots) + (rate - 0.5 * vols * vols) * T

    # Cholesky of Sigma (add tiny jitter only if PSD boundary)
    chol = np.linalg.cholesky(Sigma)
    # Direction of log G = w^T X = mu_g + (chol^T w)^T Z
    a_g = chol.T @ w
    sd_g = float(np.linalg.norm(a_g))
    e_dir = a_g / sd_g
    mu_g = float(w @ mu)
    beta = chol @ e_dir  # Cov(X_i, Y) / sd_g
    monotone = bool(np.all(beta > 0.0))

    batch = 25000
    n_batches = n_paths // batch
    crude_all = np.empty(n_batches * batch)
    geom_all = np.empty(n_batches * batch)
    split_all = np.empty(n_batches * batch)
    smooth_all = np.empty(n_batches * batch) if monotone else None

    for b_idx in range(n_batches):
        i0, i1 = b_idx * batch, (b_idx + 1) * batch
        Z = rng.standard_normal((m, batch))
        X = mu[:, None] + chol @ Z
        S = np.exp(X)
        A = w @ S
        G = np.exp(w @ X)
        crude_all[i0:i1] = np.maximum(strike - A, 0.0)
        geom_all[i0:i1] = np.maximum(strike - G, 0.0)
        split_all[i0:i1] = np.where(G < strike, np.maximum(A - strike, 0.0), 0.0)

        if monotone:
            # Orthogonal decomposition Z = x * e_dir + Z_perp
            x_proj = e_dir @ Z
            Z_perp = Z - np.outer(e_dir, x_proj)
            alpha = (mu[:, None] + chol @ Z_perp) - math.log(strike)
            xg = (math.log(strike) - mu_g) / sd_g
            xa = np.full(batch, xg, dtype=float)
            for _ in range(40):
                st = np.exp(alpha + beta[:, None] * xa[None, :])
                avg = w @ st
                xa -= np.log(avg) * avg / (w @ (beta[:, None] * st))
                if np.max(avg) < 1.0 + 1e-12:
                    break
            half = 0.5 * (xg - xa)
            tot = np.zeros(batch)
            for node, wt in zip(_GL12_X, _GL12_W):
                xv = xa + half * (1.0 + node)
                tot += wt * ((w @ np.exp(alpha + beta[:, None] * xv[None, :])) - 1.0) * np.exp(-0.5 * xv * xv)
            smooth_all[i0:i1] = strike * half * tot / math.sqrt(2.0 * math.pi)

    v_crude = float(np.var(crude_all, ddof=1))
    v_geom = float(np.var(geom_all, ddof=1))
    cov_cg = float(np.cov(crude_all, geom_all, ddof=1)[0, 1])
    v_cv = v_crude - (cov_cg * cov_cg) / v_geom
    v_split = float(np.var(split_all, ddof=1))
    v_smooth = float(np.var(smooth_all, ddof=1)) if monotone else None

    return dict(
        monotone=monotone,
        v_crude=v_crude, v_cv=v_cv, v_split=v_split, v_smooth=v_smooth,
        gain_cv=v_crude / v_cv if v_cv > 0 else float("inf"),
        gain_split=v_crude / v_split if v_split > 0 else float("inf"),
        gain_smooth=(v_crude / v_smooth if v_smooth > 0 else float("inf")) if monotone else None,
    )


def main():
    os.makedirs("results/verify-references-v1", exist_ok=True)
    out = {}

    # 1. Exchangeable baskets m=2 and m=10, fixed vol=0.2, rho -> 1
    rhos = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
    for m in (2, 10):
        print(f"\n=== Exchangeable basket m={m}, sigma=0.2, T=1, K=100, rho -> 1 ===")
        rows = []
        w = np.full(m, 1.0 / m)
        spots = np.full(m, 100.0)
        vols = np.full(m, 0.2)
        for idx, rho in enumerate(rhos):
            corr = np.full((m, m), rho)
            np.fill_diagonal(corr, 1.0)
            th = basket_theory(spots, w, vols, corr, 100.0)
            sim = simulate_basket_gains(spots, w, vols, corr, 100.0, n_paths=200000, seed=1000 * m + idx)
            row = dict(rho=rho, R=th["R"], L=th["L"], EV=th["EV_given_K"], theory=th, sim=sim)
            rows.append(row)
            print(f"  rho={rho:5.3f}, R={th['R']:7.2f} | "
                  f"CV={sim['gain_cv']:9.1f} (th={th['pred_cv']:9.1f}) | "
                  f"Split={sim['gain_split']:11.1f} (th={th['pred_split']:11.1f}) | "
                  f"Smooth={sim['gain_smooth']:13.1f} (th={th['pred_smooth']:13.1f})")
        logR = np.log([r["R"] for r in rows])
        slopes = {
            k: float(np.polyfit(logR, np.log([r["sim"][f"gain_{k}"] for r in rows]), 1)[0])
            for k in ("cv", "split", "smooth")
        }
        slopes_th = {
            k: float(np.polyfit(logR, np.log([r["theory"][f"pred_{k}"] for r in rows]), 1)[0])
            for k in ("cv", "split", "smooth")
        }
        print(f"  Empirical log-log slopes vs R:   {slopes}")
        print(f"  Theoretical log-log slopes vs R: {slopes_th}")
        out[f"basket_m{m}"] = dict(rows=rows, empirical_slopes=slopes, theoretical_slopes=slopes_th)

    # 2. Counterexample A: L -> inf at fixed E[V | G=K] = 0.04 (m=2, sig grows, rho = 1 - 0.08/sig^2)
    print("\n=== Counterexample A: L -> inf at fixed E[V | G=K] = 0.04 (m=2, ATM K=100*exp(-0.5*sig^2)) ===")
    rows_a = []
    for idx, sig in enumerate([0.6, 1.0, 1.6, 2.4, 3.5]):
        rho = 1.0 - 0.08 / (sig * sig)
        corr = np.array([[1.0, rho], [rho, 1.0]])
        # Hold x_g = 0 (median strike K = exp(mu_g)) so strike stays centered as L grows!
        K = 100.0 * math.exp(-0.5 * sig * sig)
        th = basket_theory([100.0, 100.0], [0.5, 0.5], [sig, sig], corr, K)
        sim = simulate_basket_gains([100.0, 100.0], [0.5, 0.5], [sig, sig], corr, K, n_paths=200000, seed=3000 + idx)
        rows_a.append(dict(sig=sig, rho=rho, L=th["L"], EV=th["EV_given_K"], R=th["R"], theory=th, sim=sim))
        print(f"  sig={sig:4.1f}, L={th['L']:5.2f}, EV={th['EV_given_K']:.4f}, R={th['R']:6.2f} | "
              f"CV={sim['gain_cv']:7.1f} | Split={sim['gain_split']:9.1f} | Smooth={sim['gain_smooth']:11.1f}")
    logR_a = np.log([r["R"] for r in rows_a])
    slopes_a = {
        k: float(np.polyfit(logR_a, np.log([r["sim"][f"gain_{k}"] for r in rows_a]), 1)[0])
        for k in ("cv", "split", "smooth")
    }
    print(f"  Empirical log-log slopes vs R (expect ~0, ~1, ~2 for large L): {slopes_a}")
    out["counterexample_large_L"] = dict(rows=rows_a, empirical_slopes=slopes_a)

    # 3. Counterexample B: differing forwards S1=100, S2=120, fixed sig=0.2, rho -> 1
    print("\n=== Counterexample B: differing forwards S=(100, 120), sig=0.2, rho -> 1 ===")
    rows_b = []
    for idx, rho in enumerate([0.5, 0.8, 0.9, 0.95, 0.99]):
        corr = np.array([[1.0, rho], [rho, 1.0]])
        K = math.sqrt(100.0 * 120.0) * math.exp(-0.5 * 0.04)
        th = basket_theory([100.0, 120.0], [0.5, 0.5], [0.2, 0.2], corr, K)
        sim = simulate_basket_gains([100.0, 120.0], [0.5, 0.5], [0.2, 0.2], corr, K, n_paths=150000, seed=4000 + idx)
        rows_b.append(dict(rho=rho, R=th["R"], EV=th["EV_given_K"], gamma4_var=th["gamma4_var"], sim=sim))
        print(f"  rho={rho:5.2f}, R={th['R']:6.2f}, EV={th['EV_given_K']:.5f}, g4v={th['gamma4_var']:.4f} | "
              f"CV={sim['gain_cv']:7.1f} | Split={sim['gain_split']:8.1f} | Smooth={sim['gain_smooth']:11.1f}")
    out["counterexample_diff_forwards"] = rows_b

    # 4. Counterexample C: unequal volatilities sig=(0.15, 0.35), S=(100, 100), rho -> 1
    print("\n=== Counterexample C: unequal vols sig=(0.15, 0.35), rho -> 1 ===")
    rows_c = []
    for idx, rho in enumerate([0.5, 0.8, 0.9, 0.95, 0.99]):
        corr = np.array([[1.0, rho], [rho, 1.0]])
        K = 100.0 * math.exp(-0.25 * (0.15**2 + 0.35**2))
        th = basket_theory([100.0, 100.0], [0.5, 0.5], [0.15, 0.35], corr, K)
        sim = simulate_basket_gains([100.0, 100.0], [0.5, 0.5], [0.15, 0.35], corr, K, n_paths=150000, seed=5000 + idx)
        rows_c.append(dict(rho=rho, R=th["R"], EV=th["EV_given_K"], gamma4_var=th["gamma4_var"], sim=sim))
        print(f"  rho={rho:5.2f}, R={th['R']:6.2f}, EV={th['EV_given_K']:.5f}, g4v={th['gamma4_var']:.4f} | "
              f"CV={sim['gain_cv']:7.1f} | Split={sim['gain_split']:8.1f} | Smooth={sim['gain_smooth']:11.1f}")
    out["counterexample_unequal_vols"] = rows_c

    # 5. Counterexample D: negative correlation with basket (w=(0.7, 0.3), sig=0.2, rho=-0.9)
    print("\n=== Counterexample D: asset negatively correlated with basket w=(0.7, 0.3), rho=-0.9 ===")
    corr_d = np.array([[1.0, -0.9], [-0.9, 1.0]])
    th_d = basket_theory([100.0, 100.0], [0.7, 0.3], [0.2, 0.2], corr_d, 100.0)
    # Check fraction of paths where A'(x_G) <= 0 OR min_x A(x) > K (no root exists!)
    rng_d = np.random.default_rng(6000)
    Sigma_d = np.outer([0.2, 0.2], [0.2, 0.2]) * corr_d
    chol_d = np.linalg.cholesky(Sigma_d)
    w_d = np.array([0.7, 0.3])
    mu_d = np.log([100.0, 100.0]) - 0.5 * np.array([0.04, 0.04])
    a_g = chol_d.T @ w_d
    sd_g = float(np.linalg.norm(a_g))
    e_dir = a_g / sd_g
    beta_d = chol_d @ e_dir  # beta_d[1] < 0!
    Z = rng_d.standard_normal((2, 20000))
    Z_perp = Z - np.outer(e_dir, e_dir @ Z)
    alpha = (mu_d[:, None] + chol_d @ Z_perp) - math.log(100.0)
    xg = (math.log(100.0) - float(w_d @ mu_d)) / sd_g
    # Derivative A'(x_G) = sum w_i beta_i exp(alpha_i + beta_i x_G)
    dA_xg = w_d @ (beta_d[:, None] * np.exp(alpha + beta_d[:, None] * xg))
    # Minimum of A(x) = w1 e^{a1 + b1 x} + w2 e^{a2 + b2 x} (b1 > 0, b2 < 0):
    # A'(x_min) = 0 => w1 b1 e^{a1 + b1 x} = -w2 b2 e^{a2 + b2 x}
    x_min = (np.log(-w_d[1] * beta_d[1] / (w_d[0] * beta_d[0])) + alpha[1] - alpha[0]) / (beta_d[0] - beta_d[1])
    A_min = w_d[0] * np.exp(alpha[0] + beta_d[0] * x_min) + w_d[1] * np.exp(alpha[1] + beta_d[1] * x_min)
    frac_neg_slope = float(np.mean(dA_xg <= 0.0))
    frac_no_root = float(np.mean(A_min > 1.0))
    print(f"  beta={beta_d.tolist()}, R={th_d['R']:.2f}, frac(A'(x_G)<=0)={frac_neg_slope:.4f}, frac(min_x A(x) > K)={frac_no_root:.4f}")
    out["counterexample_neg_corr_basket"] = dict(
        beta=beta_d.tolist(), R=th_d["R"], frac_neg_slope_at_xG=frac_neg_slope, frac_no_root=frac_no_root
    )

    payload = dict(
        metadata=dict(
            stage="One-ratio R^2, R^3, R^4 check and counterexamples",
            command="benchmarks/verify_one_ratio.py",
            python=sys.version.split()[0],
            platform=platform.platform(),
            numpy=np.__version__,
            source_hashes={"benchmarks/verify_one_ratio.py": _sha256("benchmarks/verify_one_ratio.py")},
        ),
        results=out,
    )
    with open("results/verify-references-v1/one_ratio.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print("\nSaved results/verify-references-v1/one_ratio.json")


if __name__ == "__main__":
    main()
