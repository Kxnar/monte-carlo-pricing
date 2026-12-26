"""Brief 15: independent verification, stress tests, and noise-free Heston quadrature for split_greeks.py."""
import math
import numpy as np
from scipy.special import gammaln, ive, ndtr, roots_jacobi

from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM
from mcpricing.heston import Heston
from mcpricing.heston_asian_reference import _variance_range, heston_asian_put_references
from mcpricing.heston_paths import return_moments
import mcpricing.split_greeks as sg
from mcpricing.split_greeks import _heston_known, price_with_greeks, remainder_derivatives, scale_moments, scaled
from benchmarks.verify_common import exact_smooth_val, save_result

M12 = tuple(k / 12.0 for k in range(1, 13))


def _sample_heston(mod, ft, n, rng, steps=1, scheme="exact"):
    return tuple(np.array(x) for x in zip(*[(mu[0], sd[0], rng.standard_normal(n))
                                            for mu, sd in return_moments(mod, ft, (steps,), n, rng, scheme)]))


def _cir_kernel_no_wnu(model, v_from, w_to, dt):
    xi2, nu, decay = model.xi ** 2, 2.0 * model.kappa * model.theta / model.xi ** 2 - 1.0, math.exp(-model.kappa * dt)
    c = 2.0 * model.kappa / (xi2 * (1.0 - decay))
    x = 2.0 * c * np.sqrt(v_from[:, None] * w_to[None, :] * decay)
    safe = np.where(x < 1e-6, 1.0, x)
    log_b = np.where(x < 1e-6, -gammaln(nu + 1.0), np.log(ive(nu, safe)) + safe - nu * np.log(0.5 * safe))
    return np.exp((nu + 1.0) * math.log(c) - c * (v_from[:, None] * decay + w_to[None, :]) + log_b)


def check_noise_free_heston_2fix():
    """Noise-free Heston 2-fixing quadrature test (exact CIR + trapezoid), including |rho| -> 1."""
    rows, dt1, dt2, strike, n_v, n_z = [], 0.5, 0.5, 100.0, 36, 32
    hx, hw = np.polynomial.hermite_e.hermegauss(n_z)
    hw, inv_s2p = hw / math.sqrt(2.0 * math.pi), 1.0 / math.sqrt(2.0 * math.pi)
    phi = lambda x: inv_s2p * np.exp(-0.5 * x * x)
    T = np.array([[1, 0, 0, 0], [0, 0.01, 0, 0], [0, -1e-4, 1e-4, 0], [0, 0, 0, 1]])
    for rho in (-0.7, +0.5, -0.99, -0.999, -0.9999):
        model = Heston(100.0, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, rho)
        power = 2.0 * model.feller_ratio - 1.0
        half = 0.5 * math.sqrt(_variance_range(model, t=24.0))
        nodes, weights = roots_jacobi(n_v, 0, power)
        vg, wj = (half * (nodes + 1.0)) ** 2, 2.0 * weights * (half ** (power + 1.0))
        p1 = _cir_kernel_no_wnu(model, np.array([model.v0]), vg, dt1)[0] * wj
        p2 = _cir_kernel_no_wnu(model, vg, vg, dt2) * wj[None, :]
        W_v, V1, V2, disc = (p1[:, None] * p2).ravel(), np.repeat(vg, n_v), np.tile(vg, n_v), math.exp(-model.rate)

        def moments(mod):
            v1, v2 = V1 * (mod.v0 / model.v0), V2 * (mod.v0 / model.v0)
            I1, I2, tilt, carry = 0.5 * dt1 * (mod.v0 + v1), 0.5 * dt2 * (v1 + v2), mod.rho / mod.xi, mod.rate - mod.dividend
            mu1 = carry * dt1 + tilt * (v1 - mod.v0 - mod.kappa * (mod.theta * dt1 - I1)) - 0.5 * I1
            mu2 = carry * dt2 + tilt * (v2 - v1 - mod.kappa * (mod.theta * dt2 - I2)) - 0.5 * I2
            f_sd = math.sqrt(1.0 - mod.rho ** 2)
            return np.vstack((mu1, mu2)), np.vstack((f_sd * np.sqrt(I1), f_sd * np.sqrt(I2)))

        def plain_u(mod):
            mu, sd = moments(mod)
            ce = 0.5 * model.spot * (1.0 + np.exp(mu[1, :, None] + sd[1, :, None] * hx[None, :]))
            s1, m1 = sd[0, :, None], mu[0, :, None]
            d2, F = (np.log(ce / strike) + m1) / s1, ce * np.exp(m1 + 0.5 * s1 * s1)
            du = -F * ndtr(-(d2 + s1))
            return np.array([disc * float(W_v @ (a @ hw)) for a in (strike * ndtr(-d2) + du, du, du + strike * phi(d2) / s1)])

        def known_u(mod):
            mu, sd = moments(mod)
            mG, sG = mu[0] + 0.5 * mu[1], np.sqrt(sd[0] ** 2 + 0.25 * sd[1] ** 2)
            z0 = (math.log(strike / model.spot) - mG) / sG
            z1, z2 = z0 - sd[0] ** 2 / sG, z0 - (sd[0] ** 2 + 0.5 * sd[1] ** 2) / sG
            F1, F2 = 0.5 * model.spot * np.exp(mu[0] + 0.5 * sd[0] ** 2), 0.5 * model.spot * np.exp(mu[0] + mu[1] + 0.5 * (sd[0] ** 2 + sd[1] ** 2))
            p0, p1_, p2_, S_n = phi(z0), phi(z1), phi(z2), F1 * ndtr(z1) + F2 * ndtr(z2)
            f0, du = strike * ndtr(z0) - S_n, -S_n + (-strike * p0 + F1 * p1_ + F2 * p2_) / sG
            d2u = -S_n + 2.0 * (F1 * p1_ + F2 * p2_) / sG + (-strike * z0 * p0 + F1 * z1 * p1_ + F2 * z2 * p2_) / (sG * sG)
            return np.array([disc * float(W_v @ a) for a in (f0, du, d2u)])

        d_vega = lambda fn, h=1e-4: (8 * (fn(scaled(model, math.exp(h)))[0] - fn(scaled(model, math.exp(-h)))[0])
                                     - (fn(scaled(model, math.exp(2 * h)))[0] - fn(scaled(model, math.exp(-2 * h)))[0])) / (12 * h)
        mu0, sd0 = moments(model)
        sG = np.sqrt(sd0[0] ** 2 + 0.25 * sd0[1] ** 2)
        up0, up1 = -0.5 * sd0[1] / sG, sd0[0] / sG
        sm, ss = scale_moments(model, np.array([dt1, dt2]), mu0, sd0)
        gp, kn = T @ np.append(plain_u(model), d_vega(plain_u)), np.append(known_u(model), d_vega(known_u))
        eval_rem = lambda: sum(wt * (remainder_derivatives(model.spot, strike, mu0, sd0, np.vstack((up0 * zn, up1 * zn)), sm, ss) @ W_v)
                               for zn, wt in zip(hx, hw))
        gs6 = T @ (kn + disc * eval_rem())
        orig = (sg.NODES, sg.WEIGHTS)
        sg.NODES, sg.WEIGHTS = np.polynomial.legendre.leggauss(64)
        gs64 = T @ (kn + disc * eval_rem())
        sg.NODES, sg.WEIGHTS = orig
        d6, d64 = np.abs(gs6 - gp), np.abs(gs64 - gp)
        rows.append(dict(rho=rho, mass_err=abs(float(W_v.sum()) - 1.0), plain=gp.tolist(), split_6pt=gs6.tolist(),
                         abs_diff_6pt=d6.tolist(), rel_diff_6pt=(d6 / np.maximum(np.abs(gp), 1e-12)).tolist(),
                         abs_diff_64pt=d64.tolist()))
        print(f"  nf 2fix rho={rho:+.4f}: 6pt={d6.max():.2e} ({[f'{x:.1e}' for x in d6]}) | 64pt={d64.max():.2e}")
    return rows


def check_remainder_and_known_stress():
    rng, ft10 = np.random.default_rng(20261226), tuple(10 * k / 12 for k in range(1, 13))
    s5m, s5p = 100.0 * math.exp(-5 * 0.2 / math.sqrt(3)), 100.0 * math.exp(+5 * 0.2 / math.sqrt(3))
    scenarios = [
        ("gbm-m12-std", GBM(100, 0.03, 0.0, 0.2), M12, 100.0), ("gbm-m2-1day-apart", GBM(100, 0.03, 0.0, 0.2), (1 / 365, 2 / 365), 100.0),
        ("gbm-10y-m12", GBM(100, 0.03, 0.0, 0.2), ft10, 100.0), ("gbm-vol-1pct", GBM(100, 0.03, 0.0, 0.01), M12, 101.5),
        ("gbm-strike-m5sd", GBM(100, 0.0, 0.0, 0.2), M12, s5m), ("gbm-strike-p5sd", GBM(100, 0.0, 0.0, 0.2), M12, s5p),
        ("heston-rho-neg999", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.999), M12, 100.0),
        ("heston-rho-pos999", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, +0.999), M12, 100.0),
        ("heston-rho-neg9999", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.9999), M12, 100.0),
    ]
    rem_rows = []
    for cid, mod, ft, K in scenarios:
        gaps, n = np.diff(ft, prepend=0.0), 40
        if isinstance(mod, GBM):
            means = np.repeat(((mod.rate - mod.dividend - 0.5 * mod.volatility ** 2) * gaps)[:, None], n, axis=1)
            sds, z = np.repeat((mod.volatility * np.sqrt(gaps))[:, None], n, axis=1), rng.standard_normal((len(gaps), n))
        else:
            means, sds, z = _sample_heston(mod, ft, n, rng)
        code = remainder_derivatives(mod.spot, K, means, sds, z, *scale_moments(mod, gaps, means, sds))
        eu, ref, rho, fp, fm = 1e-4, np.zeros_like(code), (0.0 if isinstance(mod, GBM) else mod.rho), math.exp(1e-4), math.exp(-1e-4)
        for p in range(n):
            v0, vp, vm = (exact_smooth_val(mod.spot * f, K, means[:, p], sds[:, p], z[:, p]) for f in (1.0, fp, fm))
            area = sds[:, p] ** 2 / (1.0 - rho * rho)
            j_p = means[:, p] - (mod.rate - mod.dividend) * gaps + 0.5 * area
            vlp, vlm = (exact_smooth_val(mod.spot, K, (mod.rate - mod.dividend) * gaps + f * j_p - 0.5 * f * f * area, f * sds[:, p], z[:, p]) for f in (fp, fm))
            ref[:, p] = [v0, (vp - vm) / (2 * eu), (vp - 2 * v0 + vm) / (eu * eu), (vlp - vlm) / (2 * eu)]
        rem_rows.append(dict(id=cid, max_abs=[float(np.max(np.abs(code[i] - ref[i]))) for i in range(4)]))

    mod99 = Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.9999)
    means, sds, z = _sample_heston(mod99, M12, 200, rng)
    sm, ss = scale_moments(mod99, np.diff(M12, prepend=0.0), means, sds)
    c6, orig = remainder_derivatives(100.0, 100.0, means, sds, z, sm, ss), (sg.NODES, sg.WEIGHTS)
    sg.NODES, sg.WEIGHTS = np.polynomial.legendre.leggauss(64)
    c64 = remainder_derivatives(100.0, 100.0, means, sds, z, sm, ss)
    sg.NODES, sg.WEIGHTS = orig
    gl6 = {nm: dict(max_abs=float(np.max(np.abs(c6[i] - c64[i]))),
                    rel_mean=float(abs(c6[i].mean() - c64[i].mean()) / max(abs(c64[i].mean()), 1e-15)))
           for i, nm in enumerate(("val", "du", "d2u", "dvol"))}
    mz, sz = np.full((12, 2), -0.01), np.zeros((12, 2))
    mz[0, 1] = 0.05
    oz = remainder_derivatives(100.0, 100.0, mz, sz, np.zeros((12, 2)), mz, sz)

    k_rows, hA = [], Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7)
    for cid, mod, ft, K in [
        ("heston-caseA-atm", hA, M12, 100.0), ("heston-caseA-m5sd", hA, M12, s5m), ("heston-caseA-p5sd", hA, M12, s5p),
        ("heston-pos-rho99", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, +0.99), M12, 100.0),
        ("heston-neg-rho99", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.99), M12, 100.0),
        ("heston-2fix-1d-apart", hA, (1 / 365, 2 / 365), 100.0), ("heston-10y-m12", Heston(100, 0.03, 0.0, 0.04, 1.5, 0.04, 0.4, -0.7), ft10, 100.0),
        ("heston-vol-1pct", Heston(100, 0.03, 0.0, 1e-4, 2.0, 1e-4, 0.015, -0.7), M12, 101.5),
        ("heston-near-explode", Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.2, -0.2), (8.60,), 100.0),
    ]:
        con = AsianPut(K, ft, ft[-1])
        try:
            v1, v2 = _heston_known(mod, con), _heston_known(mod, con, tolerance=1e-11, bump=0.002)
            k_rows.append(dict(id=cid, status="OK", values=v1.tolist(), diff_vs_fine=[float(abs(a - b)) for a, b in zip(v1, v2)]))
        except Exception as exc:
            k_rows.append(dict(id=cid, status=f"RAISED: {type(exc).__name__}: {exc}"))
    return dict(scenarios=rem_rows, gl6_bias_rho9999=gl6, zero_variance_finite=bool(np.all(np.isfinite(oz)))), k_rows


def check_accuracy_and_case_c():
    acc, ft10 = [], tuple(10 * k / 12 for k in range(1, 13))
    for cid, mod, ft, K in [
        ("gbm-atm-m12", GBM(100, 0.03, 0.0, 0.2), M12, 100.0), ("gbm-otm-m12", GBM(100, 0.03, 0.0, 0.2), M12, 85.0),
        ("gbm-vol1pct", GBM(100, 0.03, 0.0, 0.01), M12, 101.5), ("gbm-10y", GBM(100, 0.03, 0.0, 0.2), ft10, 100.0),
        ("gbm-1d-apart", GBM(100, 0.03, 0.0, 0.2), (1 / 365, 2 / 365), 100.0),
    ]:
        con = AsianPut(K, ft, ft[-1])
        r, e = asian_put_reference(mod, con), price_with_greeks(mod, con, n_paths=16384, seed=101)
        rv, ev = [r.price, r.delta, r.gamma, mod.volatility * r.vega], [e.price, e.delta, e.gamma, e.vega]
        acc.append(dict(id=cid, ref=rv, est=ev, se=list(e.standard_errors), z=[(a - b) / s for a, b, s in zip(ev, rv, e.standard_errors)]))

    for cid, mod, kw in [
        ("heston-A", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), dict(frequency=400.0, variance_nodes=48)),
        ("heston-B", Heston(100, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711), dict(frequency=600.0, variance_nodes=48)),
        ("heston-C", Heston(100, 0.0, 0.0, 0.04, 0.5, 0.04, 1.0, -0.9), dict(frequency=800.0, variance_nodes=64)),
    ]:
        ref = heston_asian_put_references(mod, M12, [100.0], **kw)
        ev = 5e-3
        ref_v = (heston_asian_put_references(scaled(mod, math.exp(ev)), M12, [100.0], **kw).prices[0]
                 - heston_asian_put_references(scaled(mod, math.exp(-ev)), M12, [100.0], **kw).prices[0]) / (2 * ev)
        rv, con = [ref.prices[0], ref.deltas[0], ref.gammas[0], ref_v], AsianPut(100.0, M12, 1.0)
        for st in (1, 4, 16):
            e = price_with_greeks(mod, con, n_paths=32768, seed=202, steps=st, scheme="exact")
            ev_l = [e.price, e.delta, e.gamma, e.vega]
            zs = [(a - b) / s for a, b, s in zip(ev_l, rv, e.standard_errors)]
            acc.append(dict(id=f"{cid}-steps{st}", ref=rv, est=ev_l, se=list(e.standard_errors), z=zs))
            print(f"  {cid} steps={st:2d} (exact ref): z=[P={zs[0]:+.2f}, D={zs[1]:+.2f}, G={zs[2]:+.2f}, V={zs[3]:+.2f}]")

    mod_c, gaps, w, tails = Heston(100, 0.0, 0.0, 0.04, 0.5, 0.04, 1.0, -0.9), np.diff(M12, prepend=0.0), (np.arange(12, 0, -1) / 12.0)[:, None], []
    for scheme in ("exact", "qe", "euler"):
        for steps in (1, 4):
            means, sds, z = _sample_heston(mod_c, M12, 50000, np.random.default_rng(303), steps=steps, scheme=scheme)
            s1, sg_v = sds[0], np.sqrt(np.sum((w * sds) ** 2, axis=0))
            A = 100.0 * np.exp(np.cumsum(means + sds * z, axis=0)).mean(axis=0)
            lr_g = -A * (A < 100.0) * (z[0] / s1 - 1.0) / 10000.0
            rd = remainder_derivatives(100.0, 100.0, means, sds, z, *scale_moments(mod_c, gaps, means, sds))
            sm_g = (rd[2] - rd[1]) / 10000.0
            kurt = lambda a: float(np.mean(((a - a.mean()) / a.std()) ** 4))
            tails.append(dict(scheme=scheme, steps=steps, max_inv_s1=float(np.max(1.0 / s1)), max_inv_sg=float(np.max(1.0 / sg_v)),
                              lr_gamma=float(lr_g.mean()), lr_se=float(lr_g.std(ddof=1) / math.sqrt(50000)),
                              lr_kurt=kurt(lr_g), smooth_kurt=kurt(sm_g)))
    return acc, tails


def check_scaling_orders():
    m4, vols, out = (0.25, 0.5, 0.75, 1.0), [0.05, 0.10, 0.20, 0.40], {}
    cv_g = lambda a, g: float(np.var(a, ddof=1) / (np.var(a, ddof=1) - np.cov(a, g, ddof=1)[0, 1] ** 2 / np.var(g, ddof=1)))
    for cid, zk in (("asian-m4-atm", 0.0), ("asian-m4-p1sd", +1.0)):
        rows = []
        for idx, sig in enumerate(vols):
            rng, n, gaps = np.random.default_rng(700 + idx), 120000, np.full(4, 0.25)
            sd_g = sig * math.sqrt(float(np.minimum.outer(m4, m4).mean()))
            K = 100.0 * math.exp(-0.5 * sig * sig * float(np.mean(m4)) + sd_g * zk)
            z = rng.standard_normal((4, n))
            means, sds = np.broadcast_to((-0.5 * sig * sig * gaps)[:, None], (4, n)), np.broadcast_to((sig * np.sqrt(gaps))[:, None], (4, n))
            logs = np.cumsum(means + sds * z, axis=0)
            A, G = 100.0 * np.exp(logs).mean(axis=0), 100.0 * np.exp(logs.mean(axis=0))
            d_a, d_g, w1 = -A * (A < K) / 100.0, -G * (G < K) / 100.0, z[0] / (0.5 * sig) - 1.0
            dlog = np.cumsum(sds * z - (sig * sig * gaps)[:, None], axis=0)
            v_a, v_g = -(100.0 * np.exp(logs) * dlog).mean(axis=0) * (A < K), -G * dlog.mean(axis=0) * (G < K)
            rd = remainder_derivatives(100.0, K, means, sds, z, *scale_moments(GBM(100, 0, 0, sig), gaps, means, sds))
            rows.append(dict(vol=sig, R=sd_g / float(np.var(logs, axis=0).mean()),
                             cv_d=cv_g(d_a, d_g), cv_g=cv_g(d_a * w1 / 100, d_g * w1 / 100), cv_v=cv_g(v_a, v_g),
                             sm_d=float(np.var(d_a, ddof=1) / np.var(rd[1] / 100, ddof=1)),
                             sm_g=float(np.var(d_a * w1 / 100, ddof=1) / np.var((rd[2] - rd[1]) / 10000, ddof=1)),
                             sm_v=float(np.var(v_a, ddof=1) / np.var(rd[3], ddof=1))))
        logR = np.log([r["R"] for r in rows])
        out[cid] = dict(rows=rows, slopes={k: float(np.polyfit(logR, np.log([r[k] for r in rows]), 1)[0])
                                           for k in ("cv_d", "cv_g", "cv_v", "sm_d", "sm_g", "sm_v")})
    for lbl, Kv in (("K=S0(100)", 100.0), ("K=med(exp(-0.02))", 100.0 * math.exp(-0.02)), ("K*=exp(+0.02)", 100.0 * math.exp(+0.02))):
        Rs, gs = [], []
        for idx, rho in enumerate([0.5, 0.8, 0.9, 0.95, 0.98]):
            rng, n, sig = np.random.default_rng(900 + idx), 150000, 0.2
            z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
            w2 = rho * z1 + math.sqrt(1 - rho * rho) * z2
            S1, S2 = 100.0 * np.exp(-0.02 + sig * z1), 100.0 * np.exp(-0.02 + sig * w2)
            A, G = 0.5 * (S1 + S2), np.sqrt(S1 * S2)
            va = -(0.5 * (S1 * (sig * z1 - 0.04) + S2 * (sig * w2 - 0.04))) * (A < Kv)
            vg = -G * (0.5 * sig * (z1 + w2) - 0.04) * (G < Kv)
            Rs.append(math.sqrt(0.02 * (1 + rho)) / (0.02 * (1 - rho)))
            gs.append(cv_g(va, vg))
        out[f"basket_cv_vega_{lbl}"] = dict(Rs=Rs, gains=gs, slope=float(np.polyfit(np.log(Rs), np.log(gs), 1)[0]))
    return out


def main():
    nf = check_noise_free_heston_2fix()
    rem, known = check_remainder_and_known_stress()
    acc, tails = check_accuracy_and_case_c()
    save_result(
        "results/verify-greeks-v1/greeks_verification.json",
        "Brief 15: independent verification of split_greeks.py (exact Heston ref + noise-free 2-fixing quadrature)",
        ["mcpricing/split_greeks.py", "mcpricing/heston_asian_reference.py", "benchmarks/verify_greeks.py", "benchmarks/verify_common.py"],
        dict(results=dict(noise_free_heston_2fix=nf, remainder_derivatives_stress=rem, heston_known_stress=known,
                          full_accuracy=acc, case_c_gamma_tails=tails, scaling_orders=check_scaling_orders())),
    )


if __name__ == "__main__":
    main()
