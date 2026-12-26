"""Stage 6: independent verification of mcpricing/conditioning.py and mcpricing/scaling.py."""
import math
from types import SimpleNamespace

import numpy as np
from scipy import integrate, special

from mcpricing.conditioning import gbm_known_part, heston_known_part, smoothed_remainder
from mcpricing.gbm import AsianPut, GBM
from mcpricing.heston import Heston
from mcpricing.scaling import predicted_gains
from benchmarks.verify_common import (
    euler_heston_batches,
    exact_smooth_val,
    fast_indep_smooth,
    indep_riccati,
    save_result,
)


def indep_gbm_known_2d(S0, r, q, sig, t1, t2, K, n_gh=96):
    x, w = np.polynomial.hermite.hermgauss(n_gh)
    z, w = math.sqrt(2.0) * x, w / math.sqrt(math.pi)
    carry, dt1, dt2 = r - q, t1, t2 - t1
    log_s1 = math.log(S0) + (carry - 0.5 * sig * sig) * dt1 + sig * math.sqrt(dt1) * z
    s2, m2 = sig * math.sqrt(dt2), (carry - 0.5 * sig * sig) * dt2
    z2_cut = (2.0 * (math.log(K) - log_s1) - m2) / s2
    s1 = np.exp(log_s1)
    inner = (K - 0.5 * s1) * special.ndtr(z2_cut) - 0.5 * s1 * math.exp(carry * dt2) * special.ndtr(z2_cut - s2)
    return math.exp(-r * t2) * float(np.dot(w, inner))


def indep_heston_known_quad(model, ft, K, c):
    gaps, m = np.diff(ft, prepend=0.0), len(ft)
    k0, disc = math.log(K / model.spot), math.exp(-model.rate * float(ft[-1]))

    def joint(z):
        C0, D0 = 0j, 0j
        for k in range(m - 1, -1, -1):
            dC, D0 = indep_riccati(model, z * (m - k) / m, D0, float(gaps[k]), max_sub=32)
            C0 += dC
        stocks = 0j
        for j in range(m):
            C, D = 0j, 0j
            for k in range(m - 1, -1, -1):
                dC, D = indep_riccati(model, z * (m - k) / m + (1.0 if k <= j else 0.0), D, float(gaps[k]), max_sub=32)
                C += dC
            stocks += np.exp(C + D * model.v0)
        return np.exp(C0 + D0 * model.v0), stocks / m

    def f(u):
        z = c + 1j * u
        p, st = joint(z)
        return (np.exp(-z * k0) / z * (K * p - model.spot * st)).real / math.pi

    val, err = integrate.quad(f, 0.0, np.inf, epsabs=1e-11, epsrel=1e-10, limit=300)
    if c > 0:
        fwd = model.spot * float(np.mean(np.exp((model.rate - model.dividend) * np.asarray(ft))))
        return disc * (K - fwd - val), disc * err
    return disc * (-val), disc * err


def exact_explosion_time(model, a, b=0.0):
    beta, alpha0 = model.kappa - model.rho * model.xi * a, 0.5 * a * (a - 1.0)
    disc, p_s = beta * beta - 2.0 * model.xi * model.xi * alpha0, model.xi * model.xi * b - beta
    if disc < 0:
        rt = math.sqrt(-disc)
        return (2.0 / rt) * (0.5 * math.pi - math.atan(p_s / rt))
    if disc == 0:
        return 2.0 / p_s if p_s > 0 else float("inf")
    rt = math.sqrt(disc)
    return math.log((p_s + rt) / (p_s - rt)) / rt if p_s > rt else float("inf")


def simulate_gbm_gains(S0, r, q, sig, ft, K, *, n_paths=150000, seed=12345):
    rng = np.random.default_rng(seed)
    gaps = np.diff(ft, prepend=0.0)
    m, drifts, sds = len(gaps), (r - q - 0.5 * sig * sig) * gaps, sig * np.sqrt(gaps)
    batch = 25000
    n_tot = (n_paths // batch) * batch
    crude, geom, split, smooth = (np.empty(n_tot) for _ in range(4))
    for i in range(n_paths // batch):
        i0, i1 = i * batch, (i + 1) * batch
        z = rng.standard_normal((m, batch))
        logs = np.cumsum(drifts[:, None] + sds[:, None] * z, axis=0)
        A, G = S0 * np.exp(logs).mean(axis=0), S0 * np.exp(logs.mean(axis=0))
        crude[i0:i1], geom[i0:i1] = np.maximum(K - A, 0.0), np.maximum(K - G, 0.0)
        split[i0:i1] = np.where(G < K, np.maximum(A - K, 0.0), 0.0)
        smooth[i0:i1] = fast_indep_smooth(S0, K, np.broadcast_to(drifts[:, None], (m, batch)),
                                          np.broadcast_to(sds[:, None], (m, batch)), z)
    vc, vg = float(np.var(crude, ddof=1)), float(np.var(geom, ddof=1))
    vcv = vc - float(np.cov(crude, geom, ddof=1)[0, 1]) ** 2 / vg
    vsp, vsm = float(np.var(split, ddof=1)), float(np.var(smooth, ddof=1))
    return dict(gain_cv=vc / vcv, gain_split=vc / vsp, gain_smooth=vc / vsm)


def main():
    report = {}
    # A. gbm_known_part vs 2D GH
    part_a = []
    for cid, (S0, r, q, sig, t1, t2, K) in [
        ("atm-eq", (100.0, 0.03, 0.0, 0.2, 0.5, 1.0, 100.0)),
        ("otm-uneven", (100.0, 0.05, 0.02, 0.4, 1.0 / 365.0, 1.0, 80.0)),
        ("itm-neg-r", (100.0, -0.02, 0.06, 0.6, 0.25, 3.0, 130.0)),
        ("high-vol-5y", (100.0, 0.04, 0.01, 1.0, 2.5, 5.0, 100.0)),
    ]:
        vc = gbm_known_part(GBM(S0, r, q, sig), AsianPut(K, (t1, t2), t2))
        vr = indep_gbm_known_2d(S0, r, q, sig, t1, t2, K)
        part_a.append(dict(id=cid, code=vc, ref=vr, abs_diff=abs(vc - vr)))
    report["gbm_known_part"] = part_a

    # B. heston_known_part
    m12, m4 = tuple(k / 12.0 for k in range(1, 13)), (0.25, 0.5, 0.75, 1.0)
    m_neg, m_pos = Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.2, -0.2), Heston(100, 0.03, 0.0, 0.04, 0.3, 0.04, 1.4, 0.2)
    t_neg, t_pos = exact_explosion_time(m_neg, 1.5), exact_explosion_time(m_pos, -0.5)
    h_cases = [
        ("neg-rho-std-m12", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), m12, 100.0, 0.25, True),
        ("pos-rho-m12", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, 0.7), m12, 100.0, -0.25, True),
        ("pos-rho-m4-otm", Heston(100, 0.03, 0.01, 0.05, 1.5, 0.05, 0.6, 0.6), m4, 85.0, -0.25, True),
        ("neg-rho-high-xi-feller-viol", Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.0, -0.8), m4, 100.0, 0.25, True),
        ("neg-rho-long-5y", Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8), (1.25, 2.5, 3.75, 5.0), 100.0, 0.25, False),
        ("neg-rho-long-10y", Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8), (2.5, 5.0, 7.5, 10.0), 110.0, 0.25, False),
        ("far-otm-K50-neg-rho", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7), m4, 50.0, -0.5, False),
        ("far-itm-K180-neg-rho", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7), m4, 180.0, 0.25, False),
        ("far-otm-K50-pos-rho", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, 0.7), m4, 50.0, -0.25, False),
        ("far-itm-K180-pos-rho", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, 0.7), m4, 180.0, -0.25, False),
        ("near-explode-neg-rho-m1", m_neg, (0.98 * t_neg,), 100.0, 0.25, False),
        ("near-explode-pos-rho-m1", m_pos, (0.98 * t_pos,), 100.0, -0.25, False),
        ("past-explode-neg-rho-m1", m_neg, (1.05 * t_neg,), 100.0, 0.25, False),
        ("past-explode-pos-rho-m1", m_pos, (1.05 * t_pos,), 100.0, -0.25, False),
    ]
    part_b = []
    for cid, mod, ft, K, c_alt, do_mc in h_cases:
        rec = dict(id=cid, rho=mod.rho, K=K, T=ft[-1], m=len(ft), c_alt=c_alt)
        try:
            rec["code"] = heston_known_part(mod, SimpleNamespace(strike=K, fixing_times=ft, maturity=ft[-1]))
            rec["code_error"] = None
        except Exception as exc:
            rec["code"], rec["code_error"] = None, f"{type(exc).__name__}: {exc}"
        if "past-explode" not in cid:
            vq, qe = indep_heston_known_quad(mod, ft, K, c_alt)
            rec["quad_alt_contour"], rec["quad_err"] = vq, qe
            if rec["code"] is not None:
                rec["abs_diff_quad"] = abs(rec["code"] - vq)
        if do_mc:
            gaps = np.diff(ft, prepend=0.0)
            steps = [max(20, int(math.ceil(g * 1000))) for g in gaps]
            disc = math.exp(-mod.rate * ft[-1])
            obs = np.concatenate([
                0.5 * disc * (np.where(G[0] < K, K - A[0], 0.0) + np.where(G[1] < K, K - A[1], 0.0))
                for A, G in euler_heston_batches(mod, ft, n_pairs=30000, steps_per_gap=steps, seed=20261226)
            ])
            rec["mc_mean"], rec["mc_se"] = float(obs.mean()), float(obs.std(ddof=1) / math.sqrt(len(obs)))
            if rec["code"] is not None:
                rec["mc_z"] = (rec["mc_mean"] - rec["code"]) / rec["mc_se"]
        part_b.append(rec)
    report["heston_known_part"] = part_b

    # C. smoothed_remainder m=1, 2, 12
    rng_s, part_c = np.random.default_rng(20261226), []
    for cid, m_f, sig, T, r, q, K in [
        ("m1-atm", 1, 0.2, 1.0, 0.03, 0.0, 100.0), ("m2-std", 2, 0.2, 1.0, 0.03, 0.0, 100.0),
        ("m2-high-vol-5y", 2, 1.0, 5.0, 0.03, 0.0, 100.0), ("m2-uneven-1d-1y", 2, 0.3, 1.0, 0.03, 0.0, 100.0),
        ("m12-std", 12, 0.2, 1.0, 0.03, 0.0, 100.0), ("m12-otm", 12, 0.2, 1.0, 0.03, 0.0, 85.0),
        ("m12-itm", 12, 0.2, 1.0, 0.03, 0.0, 115.0), ("m12-high-vol-5y", 12, 1.0, 5.0, 0.05, 0.0, 100.0),
        ("m12-large-carry", 12, 0.1, 3.0, 0.15, 0.0, 120.0),
    ]:
        gaps = np.array([1.0 / 365.0, 364.0 / 365.0]) if cid == "m2-uneven-1d-1y" else np.full(m_f, T / m_f)
        means = np.repeat(((r - q - 0.5 * sig * sig) * gaps)[:, None], 200, axis=1)
        sds = np.repeat((sig * np.sqrt(gaps))[:, None], 200, axis=1)
        if cid == "m12-std":
            sds[:, 0] = 0.0
        z = rng_s.standard_normal((m_f, 200))
        vc = smoothed_remainder(100.0, K, means, sds, z)
        ve = np.array([exact_smooth_val(100.0, K, means[:, p], sds[:, p], z[:, p]) for p in range(200)])
        part_c.append(dict(id=cid, m=m_f, max_abs_err=float(np.max(np.abs(vc - ve))), mean_exact=float(ve.mean())))
    report["smoothed_remainder"] = part_c

    # D. predicted_gains on new schedules, strikes, carry + vol sweeps
    new_cases = [
        ("m2-atm-r0", 0.0, 0.0, 0.2, (0.5, 1.0), 0.0), ("m4-atm-r0", 0.0, 0.0, 0.2, m4, 0.0),
        ("m52-atm-r0", 0.0, 0.0, 0.2, tuple(k / 52.0 for k in range(1, 53)), 0.0),
        ("uneven-1d-1y", 0.0, 0.0, 0.2, (1.0 / 365.0, 1.0), 0.0), ("uneven-1m-2m-1y", 0.0, 0.0, 0.2, (1 / 12, 2 / 12, 1.0), 0.0),
        ("m12-strike-m2sd", 0.0, 0.0, 0.2, m12, -2.0), ("m12-strike-m1sd", 0.0, 0.0, 0.2, m12, -1.0),
        ("m12-strike-p1sd", 0.0, 0.0, 0.2, m12, +1.0), ("m12-strike-p2sd", 0.0, 0.0, 0.2, m12, +2.0),
        ("m12-r05-q0-sig20", 0.05, 0.0, 0.2, m12, 0.0), ("m12-r08-q0-sig05", 0.08, 0.0, 0.05, m12, 0.0),
        ("m12-r02-q08-sig10", 0.02, 0.08, 0.10, m12, 0.0), ("m12-neg-r-high-q", -0.02, 0.06, 0.15, m12, 0.0),
    ]
    part_d1 = []
    for idx, (cid, r, q, sig, ft, zk) in enumerate(new_cases):
        t_arr = np.asarray(ft, dtype=float)
        sd_g = sig * math.sqrt(float(np.minimum.outer(t_arr, t_arr).mean()))
        K = 100.0 * math.exp((r - q - 0.5 * sig * sig) * float(t_arr.mean()) + sd_g * zk)
        pg = predicted_gains(GBM(100.0, r, q, sig), AsianPut(K, ft, ft[-1]))
        sim = simulate_gbm_gains(100.0, r, q, sig, ft, K, seed=50000 + idx)
        part_d1.append(dict(id=cid, K=K, pred=dict(cv=pg.control, split=pg.split, smooth=pg.smoothed), sim=sim))
    report["predicted_gains_new_cases"] = part_d1

    ft_5y = tuple(5.0 * k / 12.0 for k in range(1, 13))
    K_ext = 100.0 * math.exp((0.20 - 0.5 * 0.01**2) * float(np.mean(ft_5y)))
    try:
        eg = predicted_gains(GBM(100.0, 0.20, 0.0, 0.01), AsianPut(K_ext, ft_5y, 5.0))
        report["extreme_carry_probe"] = dict(K=K_ext, predicted_gains=[eg.control, eg.split, eg.smoothed])
    except ValueError as exc:
        report["extreme_carry_probe"] = dict(K=K_ext, refused=str(exc))

    part_d2, vols = {}, [0.05, 0.1, 0.2, 0.4, 0.8]
    for sid, r, q, zk in [("m4-atm-r0", 0.0, 0.0, 0.0), ("m4-p1sd-r0", 0.0, 0.0, 1.0),
                          ("m4-m1sd-r0", 0.0, 0.0, -1.0), ("m4-atm-r05", 0.05, 0.0, 0.0)]:
        rows_s = []
        for j, sig in enumerate(vols):
            t_arr = np.asarray(m4, dtype=float)
            sd_g = sig * math.sqrt(float(np.minimum.outer(t_arr, t_arr).mean()))
            K = 100.0 * math.exp((r - q - 0.5 * sig * sig) * float(t_arr.mean()) + sd_g * zk)
            pg = predicted_gains(GBM(100.0, r, q, sig), AsianPut(K, m4, 1.0))
            sim = simulate_gbm_gains(100.0, r, q, sig, m4, K, seed=70000 + j)
            pred = dict(cv=pg.control, split=pg.split, smooth=pg.smoothed)
            sim_d = dict(cv=sim["gain_cv"], split=sim["gain_split"], smooth=sim["gain_smooth"])
            rows_s.append(dict(vol=sig, K=K, pred=pred, sim=sim_d,
                               rel_err={k: (pred[k] - sim_d[k]) / sim_d[k] for k in pred}))
        x_log = np.log([v * v for v in vols[:4]])
        slopes = {k: float(np.polyfit(x_log, np.log([row["sim"][k] for row in rows_s[:4]]), 1)[0])
                  for k in ("cv", "split", "smooth")}
        part_d2[sid] = dict(rows=rows_s, fitted_slopes=slopes)
    report["volatility_sweeps"] = part_d2

    save_result(
        "results/verify-references-v1/stage6_conditioning.json",
        "Stage 6: mcpricing/conditioning.py verification",
        ["mcpricing/conditioning.py", "mcpricing/scaling.py", "benchmarks/verify_conditioning.py", "benchmarks/verify_common.py"],
        dict(results=report),
    )


if __name__ == "__main__":
    main()
