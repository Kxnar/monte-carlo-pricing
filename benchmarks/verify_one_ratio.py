"""Numerical check and counterexamples for the one-ratio R^2, R^3, R^4 claim."""
import math
import numpy as np
from scipy import special

from benchmarks.verify_common import GL12_W, GL12_X, save_result


def basket_theory(spots, weights, vols, corr, strike, T=1.0, rate=0.0):
    spots, w, vols, corr = (np.asarray(x, dtype=float) for x in (spots, weights, vols, corr))
    Sigma = T * np.outer(vols, vols) * corr
    mu = np.log(spots) + (rate - 0.5 * vols * vols) * T
    mu_g, L = float(w @ mu), float(w @ Sigma @ w)
    sd_g = math.sqrt(L)
    x_g = (math.log(strike) - mu_g) / sd_g
    cov_xy = Sigma @ w
    slope, beta = cov_xy / L, cov_xy / sd_g
    Sigma_cond = Sigma - np.outer(cov_xy, cov_xy) / L
    sw = np.sqrt(w)
    A_mat = (sw[:, None] * Sigma_cond) * sw[None, :]
    mu_t = sw * ((mu - mu_g) + (slope - 1.0) * sd_g * x_g)

    k, img, Mp = [], mu_t.copy(), A_mat.copy()
    for n in (1, 2, 3, 4):
        k.append((2 ** (n - 1)) * math.factorial(n - 1) * (float(np.trace(Mp)) + n * float(np.dot(mu_t, img))))
        img = A_mat @ img
        if n < 4:
            Mp = Mp @ A_mat
    EV = k[0]
    EV2 = k[1] + EV ** 2
    EV3 = k[2] + 3.0 * EV * k[1] + EV ** 3
    EV4 = k[3] + 4.0 * EV * k[2] + 3.0 * k[1] ** 2 + 6.0 * EV ** 2 * k[1] + EV ** 4
    R = sd_g / EV if EV > 0 else float("inf")

    f_G = math.exp(-0.5 * x_g * x_g) / math.sqrt(2.0 * math.pi) / (strike * sd_g)
    d2, d3, d4 = EV2 * (0.5 * strike) ** 2, EV3 * (0.5 * strike) ** 3, EV4 * (0.5 * strike) ** 4
    v_split, v_smooth = f_G * d3 / 3.0 - (f_G * d2 / 2.0) ** 2, (0.5 * f_G) ** 2 * (d4 - d2 * d2)

    z = np.linspace(-9.0, 9.0, 8001)
    dens = np.exp(-0.5 * z * z)
    dens /= dens.sum()
    G_z = np.exp(mu_g + sd_g * z)
    ctrl = np.maximum(strike - G_z, 0.0)
    mt_z = sw[:, None] * ((mu - mu_g)[:, None] + (slope - 1.0)[:, None] * sd_g * z[None, :])
    k1_z = float(np.trace(A_mat)) + np.sum(mt_z * mt_z, axis=0)
    k2_z = 2.0 * (float(np.trace(A_mat @ A_mat)) + 2.0 * np.sum(mt_z * (A_mat @ mt_z), axis=0))
    half = 0.5 * G_z * (G_z < strike)
    gap = half * k1_z
    avg = lambda a: float(dens @ a)
    cov = lambda a, b: avg(a * b) - avg(a) * avg(b)
    noise = avg(half * half * (k2_z + k1_z * k1_z)) - avg(gap) ** 2
    tot = cov(ctrl, ctrl) - 2.0 * cov(ctrl, gap) + noise
    left = noise - cov(ctrl, gap) ** 2 / cov(ctrl, ctrl)
    return dict(L=L, sd_g=sd_g, x_g=x_g, EV_given_K=EV, R=R, min_beta=float(beta.min()),
                gamma3=EV3 / EV ** 3, gamma4_var=(EV4 - EV2 ** 2) / EV ** 4,
                pred_cv=tot / left, pred_split=tot / v_split if v_split > 0 else float("nan"),
                pred_smooth=tot / v_smooth if v_smooth > 0 else float("inf"))


def simulate_basket_gains(spots, weights, vols, corr, strike, T=1.0, rate=0.0, *, n_paths=200000, seed=2026):
    rng = np.random.default_rng(seed)
    spots, w, vols, corr = (np.asarray(x, dtype=float) for x in (spots, weights, vols, corr))
    m = len(spots)
    Sigma = T * np.outer(vols, vols) * corr
    mu = np.log(spots) + (rate - 0.5 * vols * vols) * T
    chol = np.linalg.cholesky(Sigma)
    a_g = chol.T @ w
    sd_g = float(np.linalg.norm(a_g))
    e_dir, mu_g = a_g / sd_g, float(w @ mu)
    beta = chol @ e_dir
    monotone = bool(np.all(beta > 0.0))

    batch = 25000
    n_tot = (n_paths // batch) * batch
    crude, geom, split = np.empty(n_tot), np.empty(n_tot), np.empty(n_tot)
    smooth = np.empty(n_tot) if monotone else None
    for b_idx in range(n_paths // batch):
        i0, i1 = b_idx * batch, (b_idx + 1) * batch
        Z = rng.standard_normal((m, batch))
        X = mu[:, None] + chol @ Z
        A, G = w @ np.exp(X), np.exp(w @ X)
        crude[i0:i1], geom[i0:i1] = np.maximum(strike - A, 0.0), np.maximum(strike - G, 0.0)
        split[i0:i1] = np.where(G < strike, np.maximum(A - strike, 0.0), 0.0)
        if monotone:
            alpha = (mu[:, None] + chol @ (Z - np.outer(e_dir, e_dir @ Z))) - math.log(strike)
            xg = (math.log(strike) - mu_g) / sd_g
            xa = np.full(batch, xg)
            for _ in range(40):
                st = np.exp(alpha + beta[:, None] * xa[None, :])
                avg = w @ st
                xa -= np.log(avg) * avg / (w @ (beta[:, None] * st))
                if np.max(avg) < 1.0 + 1e-12:
                    break
            half, tot = 0.5 * (xg - xa), np.zeros(batch)
            for node, wt in zip(GL12_X, GL12_W):
                xv = xa + half * (1.0 + node)
                tot += wt * ((w @ np.exp(alpha + beta[:, None] * xv[None, :])) - 1.0) * np.exp(-0.5 * xv * xv)
            smooth[i0:i1] = strike * half * tot / math.sqrt(2.0 * math.pi)

    vc, vg = float(np.var(crude, ddof=1)), float(np.var(geom, ddof=1))
    vcv = vc - float(np.cov(crude, geom, ddof=1)[0, 1]) ** 2 / vg
    vsp, vsm = float(np.var(split, ddof=1)), float(np.var(smooth, ddof=1)) if monotone else None
    return dict(monotone=monotone, v_crude=vc, v_cv=vcv, v_split=vsp, v_smooth=vsm,
                gain_cv=vc / vcv, gain_split=vc / vsp, gain_smooth=(vc / vsm if monotone else None))


def main():
    out = {}
    rhos = [0.5, 0.8, 0.9, 0.95, 0.98, 0.99]
    for m in (2, 10):
        w, spots, vols = np.full(m, 1.0 / m), np.full(m, 100.0), np.full(m, 0.2)
        rows = []
        for idx, rho in enumerate(rhos):
            corr = np.full((m, m), rho)
            np.fill_diagonal(corr, 1.0)
            th = basket_theory(spots, w, vols, corr, 100.0)
            sim = simulate_basket_gains(spots, w, vols, corr, 100.0, n_paths=200000, seed=1000 * m + idx)
            rows.append(dict(rho=rho, R=th["R"], L=th["L"], EV=th["EV_given_K"], theory=th, sim=sim))
        logR = np.log([r["R"] for r in rows])
        slopes = {k: float(np.polyfit(logR, np.log([r["sim"][f"gain_{k}"] for r in rows]), 1)[0]) for k in ("cv", "split", "smooth")}
        slopes_th = {k: float(np.polyfit(logR, np.log([r["theory"][f"pred_{k}"] for r in rows]), 1)[0]) for k in ("cv", "split", "smooth")}
        print(f"m={m:2d} slopes emp={slopes} th={slopes_th}")
        out[f"basket_m{m}"] = dict(rows=rows, empirical_slopes=slopes, theoretical_slopes=slopes_th)

    # Counterexample A: L -> inf at fixed EV = 0.04
    rows_a = []
    for idx, sig in enumerate([0.6, 1.0, 1.6, 2.4, 3.5]):
        rho = 1.0 - 0.08 / (sig * sig)
        corr, K = np.array([[1.0, rho], [rho, 1.0]]), 100.0 * math.exp(-0.5 * sig * sig)
        th = basket_theory([100.0, 100.0], [0.5, 0.5], [sig, sig], corr, K)
        sim = simulate_basket_gains([100.0, 100.0], [0.5, 0.5], [sig, sig], corr, K, n_paths=200000, seed=3000 + idx)
        rows_a.append(dict(sig=sig, rho=rho, L=th["L"], EV=th["EV_given_K"], R=th["R"], theory=th, sim=sim))
    logR_a = np.log([r["R"] for r in rows_a])
    slopes_a = {k: float(np.polyfit(logR_a, np.log([r["sim"][f"gain_{k}"] for r in rows_a]), 1)[0]) for k in ("cv", "split", "smooth")}
    print("Counterexample A (large L) slopes:", slopes_a)
    out["counterexample_large_L"] = dict(rows=rows_a, empirical_slopes=slopes_a)

    # Counterexamples B (differing forwards) and C (unequal vols)
    for key, spots, vols, K_val, base_seed in [
        ("counterexample_diff_forwards", [100.0, 120.0], [0.2, 0.2], math.sqrt(12000.0) * math.exp(-0.02), 4000),
        ("counterexample_unequal_vols", [100.0, 100.0], [0.15, 0.35], 100.0 * math.exp(-0.25 * (0.15**2 + 0.35**2)), 5000),
    ]:
        rows_bc = []
        for idx, rho in enumerate([0.5, 0.8, 0.9, 0.95, 0.99]):
            corr = np.array([[1.0, rho], [rho, 1.0]])
            th = basket_theory(spots, [0.5, 0.5], vols, corr, K_val)
            sim = simulate_basket_gains(spots, [0.5, 0.5], vols, corr, K_val, n_paths=150000, seed=base_seed + idx)
            rows_bc.append(dict(rho=rho, R=th["R"], EV=th["EV_given_K"], gamma4_var=th["gamma4_var"], sim=sim))
        out[key] = rows_bc

    # Counterexample D: negative correlation with basket
    corr_d = np.array([[1.0, -0.9], [-0.9, 1.0]])
    th_d = basket_theory([100.0, 100.0], [0.7, 0.3], [0.2, 0.2], corr_d, 100.0)
    chol_d = np.linalg.cholesky(0.04 * corr_d)
    w_d, mu_d = np.array([0.7, 0.3]), np.log([100.0, 100.0]) - 0.02
    a_g = chol_d.T @ w_d
    e_dir = a_g / float(np.linalg.norm(a_g))
    beta_d = chol_d @ e_dir
    Z = np.random.default_rng(6000).standard_normal((2, 20000))
    alpha = (mu_d[:, None] + chol_d @ (Z - np.outer(e_dir, e_dir @ Z))) - math.log(100.0)
    xg = (math.log(100.0) - float(w_d @ mu_d)) / float(np.linalg.norm(a_g))
    dA_xg = w_d @ (beta_d[:, None] * np.exp(alpha + beta_d[:, None] * xg))
    x_min = (np.log(-w_d[1] * beta_d[1] / (w_d[0] * beta_d[0])) + alpha[1] - alpha[0]) / (beta_d[0] - beta_d[1])
    A_min = w_d[0] * np.exp(alpha[0] + beta_d[0] * x_min) + w_d[1] * np.exp(alpha[1] + beta_d[1] * x_min)
    out["counterexample_neg_corr_basket"] = dict(
        beta=beta_d.tolist(), R=th_d["R"],
        frac_neg_slope_at_xG=float(np.mean(dA_xg <= 0.0)), frac_no_root=float(np.mean(A_min > 1.0)),
    )
    save_result("results/verify-references-v1/one_ratio.json", "One-ratio R^2, R^3, R^4 check and counterexamples",
                ["benchmarks/verify_one_ratio.py", "benchmarks/verify_common.py"], dict(results=out))


if __name__ == "__main__":
    main()
