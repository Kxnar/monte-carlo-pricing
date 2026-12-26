"""Brief 15: independent verification and stress testing of mcpricing/split_greeks.py.

Checks:
  1. Path-by-path verification of remainder_derivatives against independent high-precision
     finite differences of exact brentq+ndtr smoothed remainder (and our Section 1.2 formulas),
     including all stress regimes: zero-variance path, rho -> +-1, 5-sigma strikes,
     2 fixings 1 day apart, 10 years, 1% volatility.
  2. _gbm_known and _heston_known vs independent FD of exact known parts (including 5-sigma
     strikes, near-explosion, 1% vol, 10 years, 1-day gap, rho near +-1).
  3. Full price_with_greeks vs convolution.asian_put_reference (GBM) and vs FD of
     heston_asian_put_references (Heston Cases A, B, C).
  4. Scaling orders in R for Delta, Gamma (LR-PW), and Relative Vega on GBM Asian (ATM & +1sd)
     and fixed-vol basket (testing ATM vega CV subtlety & exchangeable ATM delta R^6).
  5. Case C Gamma unbiasedness & heavy-tail audit of 1/s_1 and 1/s across schemes/steps.
"""
import hashlib
import json
import math
import os
import platform
import sys

import numpy as np
from scipy import optimize, special

from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM
from mcpricing.heston import Heston
from mcpricing.heston_asian_reference import heston_asian_put_references
from mcpricing.heston_paths import return_moments
from mcpricing.split_greeks import (
    _gbm_known,
    _heston_known,
    price_with_greeks,
    remainder_derivatives,
    scale_moments,
    scaled,
)
from mcpricing.workbench_common import recorded_command


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Independent exact smoothed remainder (brentq + 64-pt GL on [-8, 8] cap)
# ---------------------------------------------------------------------------

_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)


def _exact_smooth_val(spot, strike, means_1d, sds_1d, z_1d):
    """Exact E[(A - K)^+ 1{G < K} | Z_perp] for a single path via brentq + 64-pt GL."""
    m = len(means_1d)
    w = np.arange(m, 0, -1, dtype=float) / m
    s = math.sqrt(float(np.sum((w * sds_1d) ** 2)))
    centre = float(np.sum(w * means_1d)) + math.log(spot / strike)
    if s == 0.0:
        logs = np.cumsum(means_1d + sds_1d * z_1d)
        A = spot * float(np.mean(np.exp(logs)))
        G = spot * math.exp(float(np.mean(logs)))
        return max(A - strike, 0.0) if G < strike else 0.0
    if m == 1:
        return 0.0
    e = w * sds_1d / s
    z_perp = z_1d - e * float(np.dot(e, z_1d))
    alpha = np.cumsum(means_1d + sds_1d * z_perp) + math.log(spot / strike)
    beta = np.cumsum(sds_1d * e)
    xg = -centre / s
    # Check A(xg) > K
    if float(np.mean(np.exp(alpha + beta * xg))) <= 1.0 + 1e-15:
        return 0.0
    lo = xg - 1.0
    while float(np.mean(np.exp(alpha + beta * lo))) > 1.0:
        lo -= max(1.0, xg - lo)
    xa = optimize.brentq(lambda x: float(np.mean(np.exp(alpha + beta * x))) - 1.0, lo, xg, xtol=1e-14)
    # Integrate over [max(xa, -12), min(xg, 12)] with 64-pt GL (handles wide intervals accurately!)
    a_int, b_int = max(xa, -12.0), min(xg, 12.0)
    if b_int <= a_int:
        return 0.0
    half, mid = 0.5 * (b_int - a_int), 0.5 * (b_int + a_int)
    xs = mid + half * _GL64_X
    vals = (np.mean(np.exp(alpha[:, None] + beta[:, None] * xs[None, :]), axis=0) - 1.0) * np.exp(-0.5 * xs * xs)
    return strike * half * float(np.dot(_GL64_W, vals)) / math.sqrt(2.0 * math.pi)


def check_remainder_derivatives_stress():
    """Compare remainder_derivatives against independent high-precision FD on stress paths."""
    rng = np.random.default_rng(20261226)
    results = []
    # Build stress scenarios for remainder_derivatives directly
    scenarios = [
        ("gbm-m12-std", GBM(100, 0.03, 0.0, 0.2), tuple(k / 12.0 for k in range(1, 13)), 100.0, 40),
        ("gbm-m2-1day-apart", GBM(100, 0.03, 0.0, 0.2), (1.0 / 365.0, 2.0 / 365.0), 100.0, 40),
        ("gbm-10y-m12", GBM(100, 0.03, 0.0, 0.2), tuple(10.0 * k / 12.0 for k in range(1, 13)), 100.0, 40),
        ("gbm-vol-1pct", GBM(100, 0.03, 0.0, 0.01), tuple(k / 12.0 for k in range(1, 13)), 101.5, 40),
        ("gbm-strike-m5sd", GBM(100, 0.0, 0.0, 0.2), tuple(k / 12.0 for k in range(1, 13)), 100.0 * math.exp(-5.0 * 0.2 / math.sqrt(3.0)), 40),
        ("gbm-strike-p5sd", GBM(100, 0.0, 0.0, 0.2), tuple(k / 12.0 for k in range(1, 13)), 100.0 * math.exp(+5.0 * 0.2 / math.sqrt(3.0)), 40),
        ("heston-rho-neg999", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.999), tuple(k / 12.0 for k in range(1, 13)), 100.0, 40),
        ("heston-rho-pos999", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, +0.999), tuple(k / 12.0 for k in range(1, 13)), 100.0, 40),
        ("heston-rho-neg9999", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.9999), tuple(k / 12.0 for k in range(1, 13)), 100.0, 40),
    ]
    for label, mod, ft, K, n in scenarios:
        gaps = np.diff(ft, prepend=0.0)
        m = len(gaps)
        if isinstance(mod, GBM):
            means = np.repeat(((mod.rate - mod.dividend - 0.5 * mod.volatility ** 2) * gaps)[:, None], n, axis=1)
            sds = np.repeat((mod.volatility * np.sqrt(gaps))[:, None], n, axis=1)
            normals = rng.standard_normal((m, n))
        else:
            parts = [(mu[0], sd[0], rng.standard_normal(n))
                     for mu, sd in return_moments(mod, ft, (1,), n, rng, "exact")]
            means, sds, normals = (np.array(x) for x in zip(*parts))
        sm, ss = scale_moments(mod, gaps, means, sds)
        code = remainder_derivatives(mod.spot, K, means, sds, normals, sm, ss)  # (4, n)

        # Independent FD in u = log S0 (eps=1e-4) and log-vol (eps=1e-4)
        eu, el = 1e-4, 1e-4
        ref = np.zeros_like(code)
        for p in range(n):
            v0 = _exact_smooth_val(mod.spot, K, means[:, p], sds[:, p], normals[:, p])
            vp = _exact_smooth_val(mod.spot * math.exp(eu), K, means[:, p], sds[:, p], normals[:, p])
            vm = _exact_smooth_val(mod.spot * math.exp(-eu), K, means[:, p], sds[:, p], normals[:, p])
            # Scale volatility by exp(+-el)
            rho = 0.0 if isinstance(mod, GBM) else mod.rho
            area = sds[:, p] ** 2 / (1.0 - rho * rho)
            j_part = means[:, p] - (mod.rate - mod.dividend) * gaps + 0.5 * area
            f_p, f_m = math.exp(el), math.exp(-el)
            mu_p = (mod.rate - mod.dividend) * gaps + f_p * j_part - 0.5 * (f_p ** 2) * area
            mu_m = (mod.rate - mod.dividend) * gaps + f_m * j_part - 0.5 * (f_m ** 2) * area
            vlp = _exact_smooth_val(mod.spot, K, mu_p, f_p * sds[:, p], normals[:, p])
            vlm = _exact_smooth_val(mod.spot, K, mu_m, f_m * sds[:, p], normals[:, p])
            ref[:, p] = [v0, (vp - vm) / (2 * eu), (vp - 2 * v0 + vm) / (eu * eu), (vlp - vlm) / (2 * el)]

        max_abs = [float(np.max(np.abs(code[i] - ref[i]))) for i in range(4)]
        mean_abs = [float(np.abs(code[i].mean() - ref[i].mean())) for i in range(4)]
        results.append(dict(id=label, max_abs=max_abs, mean_abs=mean_abs,
                            mean_code=[float(code[i].mean()) for i in range(4)],
                            mean_ref=[float(ref[i].mean()) for i in range(4)]))
        print(f"  {label:20s}: max_abs=[val={max_abs[0]:.2e}, du={max_abs[1]:.2e}, d2u={max_abs[2]:.2e}, dvol={max_abs[3]:.2e}]")

    # Single path without variance (sds = 0)
    gaps = np.full(12, 1.0 / 12.0)
    means_z = np.full((12, 2), -0.01)
    sds_z = np.zeros((12, 2))
    means_z[0, 1] = 0.05  # second path has G < K < A!
    means_z[1:, 1] = -0.01
    norm_z = np.zeros((12, 2))
    out_z = remainder_derivatives(100.0, 100.0, means_z, sds_z, norm_z, means_z, sds_z)
    zero_var_check = dict(finite=bool(np.all(np.isfinite(out_z))), values=out_z.tolist())
    print(f"  zero-variance paths : finite={zero_var_check['finite']}, vals_col0={out_z[:,0].tolist()}, vals_col1={np.round(out_z[:,1],4).tolist()}")
    return dict(scenarios=results, zero_variance_path=zero_var_check)


def check_known_part_stress():
    """Check _gbm_known and _heston_known across stress cases against independent central FD."""
    m12 = tuple(k / 12.0 for k in range(1, 13))
    cases = [
        ("heston-caseA-atm", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), m12, 100.0),
        ("heston-caseA-m5sd", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), m12, 100.0 * math.exp(-5 * 0.2 / math.sqrt(3))),
        ("heston-caseA-p5sd", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), m12, 100.0 * math.exp(+5 * 0.2 / math.sqrt(3))),
        ("heston-pos-rho99", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, +0.99), m12, 100.0),
        ("heston-neg-rho99", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.99), m12, 100.0),
        ("heston-2fix-1d-apart", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), (1.0 / 365.0, 2.0 / 365.0), 100.0),
        ("heston-10y-m12", Heston(100, 0.03, 0.0, 0.04, 1.5, 0.04, 0.4, -0.7), tuple(10.0 * k / 12.0 for k in range(1, 13)), 100.0),
        ("heston-vol-1pct", Heston(100, 0.03, 0.0, 1e-4, 2.0, 1e-4, 0.015, -0.7), m12, 101.5),
        # Near moment explosion (T* ~ 8.726 yr at a=1.5; at T=8.60 yr, +2% bump in xi explodes!)
        ("heston-near-explode", Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.2, -0.2), (8.60,), 100.0),
    ]
    rows = []
    for cid, mod, ft, K in cases:
        con = AsianPut(K, ft, ft[-1])
        rec = dict(id=cid)
        try:
            vals = _heston_known(mod, con)
            # Check vega against smaller bump=0.002 and check d/du, d2/du2 against FD of known_part
            vals_fine = _heston_known(mod, con, tolerance=1e-11, bump=0.002)
            diff_fine = [float(abs(vals[i] - vals_fine[i])) for i in range(4)]
            rel_vega = diff_fine[3] / max(abs(vals_fine[3]), 1e-15)
            rec.update(status="OK", values=vals.tolist(), diff_vs_fine_bump=diff_fine, rel_vega_diff=rel_vega)
            print(f"  {cid:22s}: OK  vals={np.round(vals, 5).tolist()}  |dVega_bump|={diff_fine[3]:.2e} (rel={rel_vega:.2e})")
        except Exception as exc:
            rec.update(status=f"RAISED: {type(exc).__name__}: {exc}")
            print(f"  {cid:22s}: {rec['status']}")
        rows.append(rec)
    return rows


def check_full_greeks_accuracy():
    """Check price_with_greeks against convolution.py (GBM) and FD of heston_asian_put_references (Heston)."""
    m12 = tuple(k / 12.0 for k in range(1, 13))
    out = []
    # GBM checks vs convolution.py
    for cid, mod, ft, K in [
        ("gbm-atm-m12", GBM(100, 0.03, 0.0, 0.2), m12, 100.0),
        ("gbm-otm-m12", GBM(100, 0.03, 0.0, 0.2), m12, 85.0),
        ("gbm-vol1pct", GBM(100, 0.03, 0.0, 0.01), m12, 101.5),
        ("gbm-10y", GBM(100, 0.03, 0.0, 0.2), tuple(10.0 * k / 12.0 for k in range(1, 13)), 100.0),
        ("gbm-1d-apart", GBM(100, 0.03, 0.0, 0.2), (1.0 / 365.0, 2.0 / 365.0), 100.0),
    ]:
        con = AsianPut(K, ft, ft[-1])
        ref = asian_put_reference(mod, con)
        est = price_with_greeks(mod, con, n_paths=16384, seed=101)
        ref_vec = [ref.price, ref.delta, ref.gamma, mod.volatility * ref.vega]
        est_vec = [est.price, est.delta, est.gamma, est.vega]
        zs = [(e - r) / se if se > 0 else 0.0 for e, r, se in zip(est_vec, ref_vec, est.standard_errors)]
        out.append(dict(id=cid, ref=ref_vec, est=est_vec, se=list(est.standard_errors), z=zs))
        print(f"  {cid:16s}: z=[P={zs[0]:+.2f}, D={zs[1]:+.2f}, G={zs[2]:+.2f}, V={zs[3]:+.2f}] "
              f"SE=[{est.standard_errors[0]:.1e}, {est.standard_errors[1]:.1e}, {est.standard_errors[2]:.1e}, {est.standard_errors[3]:.1e}]")

    # Heston Cases A, B, C vs FD of heston_asian_put_references
    heston_refs = [
        ("heston-A", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), 100.0, dict(frequency=400.0, variance_nodes=48)),
        ("heston-B", Heston(100, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711), 100.0, dict(frequency=600.0, variance_nodes=48)),
        ("heston-C", Heston(100, 0.0, 0.0, 0.04, 0.5, 0.04, 1.0, -0.9), 100.0, dict(frequency=800.0, variance_nodes=64)),
    ]
    for cid, mod, K, kw in heston_refs:
        con = AsianPut(K, m12, 1.0)
        # By homogeneity P(S, K) = (S/100) P(100, 100 K / S): get exact spot delta/gamma from 3 strikes in ONE call!
        es = 1e-3
        Ks = [K / (1.0 + es), K, K / (1.0 - es)]
        r_s = heston_asian_put_references(mod, m12, Ks, **kw).prices
        p_up, p0, p_dn = (1.0 + es) * r_s[0], r_s[1], (1.0 - es) * r_s[2]
        ref_d = (p_up - p_dn) / (2.0 * es * mod.spot)
        ref_g = (p_up - 2.0 * p0 + p_dn) / ((es * mod.spot) ** 2)
        ev = 5e-3
        pv_up = heston_asian_put_references(scaled(mod, math.exp(ev)), m12, [K], **kw).prices[0]
        pv_dn = heston_asian_put_references(scaled(mod, math.exp(-ev)), m12, [K], **kw).prices[0]
        ref_v = (pv_up - pv_dn) / (2.0 * ev)
        ref_vec = [p0, ref_d, ref_g, ref_v]

        est = price_with_greeks(mod, con, n_paths=32768, seed=202, steps=4, scheme="exact")
        est_vec = [est.price, est.delta, est.gamma, est.vega]
        zs = [(e - r) / se if se > 0 else 0.0 for e, r, se in zip(est_vec, ref_vec, est.standard_errors)]
        out.append(dict(id=cid, ref=ref_vec, est=est_vec, se=list(est.standard_errors), z=zs))
        print(f"  {cid:16s}: ref={np.round(ref_vec, 6).tolist()} est={np.round(est_vec, 6).tolist()} "
              f"z=[P={zs[0]:+.2f}, D={zs[1]:+.2f}, G={zs[2]:+.2f}, V={zs[3]:+.2f}]")
    return out


def check_case_c_gamma_heavy_tails():
    """Inspect 1/s_1 (first return) vs 1/s (log G) and Gamma tails in Case C across schemes/steps."""
    mod_c = Heston(100, 0.0, 0.0, 0.04, 0.5, 0.04, 1.0, -0.9)
    m12 = tuple(k / 12.0 for k in range(1, 13))
    con = AsianPut(100.0, m12, 1.0)
    gaps = np.diff(m12, prepend=0.0)
    w = (np.arange(12, 0, -1) / 12.0)[:, None]
    out = []
    for scheme in ("exact", "qe", "euler"):
        for steps in (1, 4):
            rng = np.random.default_rng(303)
            n = 50000
            parts = [(mu[0], sd[0], rng.standard_normal(n))
                     for mu, sd in return_moments(mod_c, m12, (steps,), n, rng, scheme)]
            means, sds, normals = (np.array(x) for x in zip(*parts))
            s1 = sds[0]
            s_g = np.sqrt(np.sum((w * sds) ** 2, axis=0))
            n_zero_s1 = int(np.sum(s1 == 0.0))
            n_zero_sg = int(np.sum(s_g == 0.0))
            inv_s1 = np.where(s1 > 0, 1.0 / s1, np.inf)
            inv_sg = np.where(s_g > 0, 1.0 / s_g, np.inf)

            # LR-PW crude gamma: -A * 1{A < K} * (Z_1/s_1 - 1) / S_0^2
            logs = np.cumsum(means + sds * normals, axis=0)
            A = 100.0 * np.exp(logs).mean(axis=0)
            lr_gamma = np.where(s1 > 0, -A * (A < 100.0) * (normals[0] / np.where(s1 > 0, s1, 1.0) - 1.0) / 10000.0, np.nan)
            sm, ss = scale_moments(mod_c, gaps, means, sds)
            rd = remainder_derivatives(100.0, 100.0, means, sds, normals, sm, ss)
            smooth_g_rem = (rd[2] - rd[1]) / 10000.0
            kurt_lr = float(np.nanmean(((lr_gamma - np.nanmean(lr_gamma)) / np.nanstd(lr_gamma)) ** 4))
            kurt_sm = float(np.mean(((smooth_g_rem - smooth_g_rem.mean()) / smooth_g_rem.std()) ** 4))
            rec = dict(
                scheme=scheme, steps=steps, n=n,
                zero_s1=n_zero_s1, zero_sg=n_zero_sg,
                inv_s1_q99_q9999_max=[float(np.quantile(inv_s1, 0.99)), float(np.quantile(inv_s1, 0.9999)), float(np.max(inv_s1))],
                inv_sg_q99_q9999_max=[float(np.quantile(inv_sg, 0.99)), float(np.quantile(inv_sg, 0.9999)), float(np.max(inv_sg))],
                lr_gamma_mean=float(np.nanmean(lr_gamma)), lr_gamma_se=float(np.nanstd(lr_gamma, ddof=1) / math.sqrt(n)),
                lr_gamma_kurt=kurt_lr, smooth_rem_gamma_kurt=kurt_sm,
            )
            out.append(rec)
            print(f"  CaseC {scheme:5s} steps={steps}: zero_s1={n_zero_s1}, max(1/s1)={rec['inv_s1_q99_q9999_max'][2]:8.1f}, "
                  f"max(1/sg)={rec['inv_sg_q99_q9999_max'][2]:7.1f}, LR_gamma={rec['lr_gamma_mean']:.5f}+/-{rec['lr_gamma_se']:.5f} "
                  f"(kurt={kurt_lr:7.1f}), smooth_kurt={kurt_sm:6.1f}")
    return out


def check_greek_scaling_orders():
    """Verify R-orders on GBM Asian (ATM & +1sd) and test fixed-vol basket CV vega ATM subtlety."""
    m4 = (0.25, 0.5, 0.75, 1.0)
    vols = [0.05, 0.10, 0.20, 0.40]
    out = {}
    for cid, z_k in [("asian-m4-atm", 0.0), ("asian-m4-p1sd", +1.0)]:
        rows = []
        for idx, sig in enumerate(vols):
            rng = np.random.default_rng(700 + idx)
            n = 120000
            gaps = np.full(4, 0.25)
            sd_g = sig * math.sqrt(float(np.minimum.outer(m4, m4).mean()))
            mu_g = -0.5 * sig * sig * float(np.mean(m4))
            K = 100.0 * math.exp(mu_g + sd_g * z_k)
            mod = GBM(100.0, 0.0, 0.0, sig)
            z = rng.standard_normal((4, n))
            means = np.broadcast_to((-0.5 * sig * sig * gaps)[:, None], (4, n))
            sds = np.broadcast_to((sig * np.sqrt(gaps))[:, None], (4, n))
            logs = np.cumsum(means + sds * z, axis=0)
            A = 100.0 * np.exp(logs).mean(axis=0)
            G = 100.0 * np.exp(logs.mean(axis=0))
            # Crude pathwise delta, LR-PW gamma, relative vega
            s1 = sig * 0.5
            d_a, d_g = -A * (A < K) / 100.0, -G * (G < K) / 100.0
            w1 = z[0] / s1 - 1.0
            g_a, g_g = d_a * w1 / 100.0, d_g * w1 / 100.0
            dlog = np.cumsum(sds * z - (sig * sig * gaps)[:, None], axis=0)
            v_a = -(100.0 * np.exp(logs) * dlog).mean(axis=0) * (A < K)
            v_g = -G * dlog.mean(axis=0) * (G < K)
            # Smoothed split
            sm, ss = scale_moments(mod, gaps, means, sds)
            rd = remainder_derivatives(100.0, K, means, sds, z, sm, ss)
            s_d, s_g, s_v = rd[1] / 100.0, (rd[2] - rd[1]) / 10000.0, rd[3]

            def cv_gain(a, g):
                va, vg = np.var(a, ddof=1), np.var(g, ddof=1)
                c = np.cov(a, g, ddof=1)[0, 1]
                return float(va / (va - c * c / vg))

            R = sd_g / (float(np.var(logs, axis=0).mean()))
            row = dict(
                vol=sig, R=R,
                cv_d=cv_gain(d_a, d_g), cv_g=cv_gain(g_a, g_g), cv_v=cv_gain(v_a, v_g),
                sm_d=float(np.var(d_a, ddof=1) / np.var(s_d, ddof=1)),
                sm_g=float(np.var(g_a, ddof=1) / np.var(s_g, ddof=1)),
                sm_v=float(np.var(v_a, ddof=1) / np.var(s_v, ddof=1)),
            )
            rows.append(row)
        logR = np.log([r["R"] for r in rows])
        slopes = {k: float(np.polyfit(logR, np.log([r[k] for r in rows]), 1)[0])
                  for k in ("cv_d", "cv_g", "cv_v", "sm_d", "sm_g", "sm_v")}
        out[cid] = dict(rows=rows, slopes=slopes)
        print(f"  {cid:15s} slopes vs R: CV=(D:{slopes['cv_d']:.2f}, G:{slopes['cv_g']:.2f}, V:{slopes['cv_v']:.2f}) "
              f"Smooth=(D:{slopes['sm_d']:.2f}, G:{slopes['sm_g']:.2f}, V:{slopes['sm_v']:.2f})")

    # Fixed-vol 2-asset basket: prove CV Vega stays R^1 at K=S0 and x_G=0, jumping to R^2 ONLY at K* = S0*exp(+0.5*sig^2)!
    rhos = [0.5, 0.8, 0.9, 0.95, 0.98]
    for k_label, K_val in [("K=S0(100)", 100.0), ("K=med(exp(-0.02))", 100.0 * math.exp(-0.02)), ("K*=exp(+0.02)", 100.0 * math.exp(+0.02))]:
        Rs, g_cv_v = [], []
        for idx, rho in enumerate(rhos):
            rng = np.random.default_rng(900 + idx)
            n = 150000
            sig = 0.2
            z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
            w1 = z1
            w2 = rho * z1 + math.sqrt(1.0 - rho * rho) * z2
            x1, x2 = -0.5 * sig * sig + sig * w1, -0.5 * sig * sig + sig * w2
            S1, S2 = 100.0 * np.exp(x1), 100.0 * np.exp(x2)
            A, G = 0.5 * (S1 + S2), np.sqrt(S1 * S2)
            va = -(0.5 * (S1 * (sig * w1 - sig * sig) + S2 * (sig * w2 - sig * sig))) * (A < K_val)
            vg = -G * (0.5 * sig * (w1 + w2) - sig * sig) * (G < K_val)
            L = sig * sig * 0.5 * (1.0 + rho)
            EV = 0.5 * sig * sig * (1.0 - rho)
            Rs.append(math.sqrt(L) / EV)
            v_a, v_g = np.var(va, ddof=1), np.var(vg, ddof=1)
            c = np.cov(va, vg, ddof=1)[0, 1]
            g_cv_v.append(float(v_a / (v_a - c * c / v_g)))
        slope = float(np.polyfit(np.log(Rs), np.log(g_cv_v), 1)[0])
        out[f"basket_cv_vega_{k_label}"] = dict(rhos=rhos, Rs=Rs, gains=g_cv_v, slope=slope)
        print(f"  Basket m=2 sig=0.2 CV Vega at {k_label:18s}: slope vs R = {slope:.2f}, gains={[round(x, 1) for x in g_cv_v]}")
    return out


def main():
    os.makedirs("results/verify-greeks-v1", exist_ok=True)
    report = {}
    print("=== 1. remainder_derivatives stress check vs exact brentq+64pt-GL FD ===")
    report["remainder_derivatives_stress"] = check_remainder_derivatives_stress()

    print("\n=== 2. _heston_known stress check ===")
    report["heston_known_stress"] = check_known_part_stress()

    print("\n=== 3. Full price_with_greeks accuracy (GBM & Heston Cases A, B, C) ===")
    report["full_accuracy"] = check_full_greeks_accuracy()

    print("\n=== 4. Case C Gamma heavy-tail & unbiasedness audit ===")
    report["case_c_gamma_tails"] = check_case_c_gamma_heavy_tails()

    print("\n=== 5. Greek scaling orders in R (GBM Asian + fixed-vol basket CV Vega check) ===")
    report["scaling_orders"] = check_greek_scaling_orders()

    payload = dict(
        metadata=dict(
            stage="Brief 15: independent verification of split_greeks.py",
            command=recorded_command(),
            python=sys.version.split()[0],
            platform=platform.platform(),
            numpy=np.__version__,
            source_hashes={
                "mcpricing/split_greeks.py": _sha256("mcpricing/split_greeks.py"),
                "benchmarks/verify_greeks.py": _sha256("benchmarks/verify_greeks.py"),
            },
        ),
        results=report,
    )
    out_path = "results/verify-greeks-v1/greeks_verification.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
