"""Stage 5: independent verification of mcpricing/heston_asian_reference.py."""
import math
import numpy as np
from scipy import integrate
from scipy.special import roots_jacobi

from mcpricing.heston import Heston, _riccati
from mcpricing.heston_asian_reference import _partial_transform, heston_asian_put_references
from benchmarks.verify_common import euler_heston_batches, indep_heston_put_quad, save_result


def check_restricted_transform_vs_riccati():
    models = [
        ("Case-A-feller1.78", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), 1.0 / 12.0),
        ("Case-B-feller0.38", Heston(100, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711), 1.0 / 12.0),
        ("Case-C-feller0.04", Heston(100, 0.0, 0.0, 0.04, 0.5, 0.04, 1.0, -0.9), 1.0 / 12.0),
    ]
    z_vals = np.array([0.0 + 0j, 1.0 + 0j, 0.5 + 3.0j, 0.5 + 15.0j, 0.0 + 10.0j, 0.2 - 5.0j])
    out = []
    for name, m, tau in models:
        power = 2.0 * m.feller_ratio - 1.0
        vmax = max(m.v0, m.theta) + 45.0 * m.xi ** 2 / (2.0 * m.kappa)
        nodes, weights = roots_jacobi(96, 0, power)
        half = 0.5 * math.sqrt(vmax)
        w, wt = (half * (nodes + 1.0)) ** 2, 2.0 * weights * (half ** (power + 1.0))
        u_arr = np.array([m.v0, 0.005, 0.15])
        psi = _partial_transform(m, z_vals, u_arr, w, tau)
        for b_end in (0.0, -2.0):
            got = np.einsum("ijk,k->ij", psi, wt * np.exp(b_end * w))
            A, D = _riccati(m, z_vals, np.full_like(z_vals, b_end), tau)
            exact = np.exp(A[:, None] + D[:, None] * u_arr[None, :])
            diff = np.abs(got - exact)
            rec = dict(model=name, b_end=b_end, max_abs_diff=float(diff.max()),
                       max_rel_diff=float(np.max(diff / np.maximum(np.abs(exact), 1e-12))))
            out.append(rec)
            print(f"  {name:18s} b={b_end:4.1f}: max_abs={rec['max_abs_diff']:.3e}")
    return out


def check_restricted_transform_vs_mc():
    m, tau, n_steps = Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), 0.25, 250
    dt, sqdt, rho_bar = tau / n_steps, math.sqrt(tau / n_steps), math.sqrt(1.0 - m.rho ** 2)
    rng = np.random.default_rng(20260501)
    xs, vs = [], []
    for _ in range(4):
        b = 40000
        x, v = np.zeros(b), np.full(b, m.v0)
        for _ in range(n_steps):
            z1, z2 = rng.standard_normal(b), rng.standard_normal(b)
            vp = np.maximum(v, 0.0)
            sqv = np.sqrt(vp)
            x += (m.rate - m.dividend - 0.5 * vp) * dt + sqv * sqdt * z1
            v += m.kappa * (m.theta - vp) * dt + m.xi * sqv * sqdt * (m.rho * z1 + rho_bar * z2)
        xs.append(x)
        vs.append(v)
    x_all, v_all = np.concatenate(xs), np.concatenate(vs)
    nu = m.feller_ratio - 1.0
    out = []
    for z in (0.0 + 0j, 0.5 + 2.0j, 0.0 + 5.0j):
        ez = np.exp(z * x_all)
        for w1, w2 in ((0.0, 0.025), (0.025, 0.045), (0.045, 0.08)):
            s = np.where((v_all >= w1) & (v_all < w2), ez, 0.0)
            mc = complex(s.mean())
            se = [float(s.real.std(ddof=1) / math.sqrt(len(s))), float(s.imag.std(ddof=1) / math.sqrt(len(s)))]
            val_fn = lambda wv, part: 0.0 if wv <= 0 else float(
                getattr(_partial_transform(m, np.array([z]), np.array([m.v0]), np.array([wv]), tau)[0, 0, 0] * wv ** nu, part)
            )
            r_re = integrate.quad(lambda wv: val_fn(wv, "real"), w1, w2, epsabs=1e-11, epsrel=1e-10)[0]
            r_im = integrate.quad(lambda wv: val_fn(wv, "imag"), w1, w2, epsabs=1e-11, epsrel=1e-10)[0]
            out.append(dict(z=str(z), bin=[w1, w2], ref=[r_re, r_im], mc=[mc.real, mc.imag], se=se,
                            zscore=[(mc.real - r_re) / se[0] if se[0] else 0.0, (mc.imag - r_im) / se[1] if se[1] else 0.0]))
    return out


def indep_heston_asian_mc(model, fixing_times, strikes, *, n_pairs=40000, steps_per_gap=40, seed=20260502):
    times = np.asarray(fixing_times, dtype=float)
    disc = math.exp(-model.rate * float(times[-1]))
    strikes = np.asarray(strikes, dtype=float)
    geom_ex = np.array([indep_heston_put_quad(model, tuple(times), float(K))[0] for K in strikes])
    steps = [max(1, int(steps_per_gap))] * len(times)
    ap, gp = [], []
    for A, G in euler_heston_batches(model, times, n_pairs=n_pairs, steps_per_gap=steps, seed=seed):
        ap.append(0.5 * disc * (np.maximum(strikes[None, :] - A[0, :, None], 0.0) + np.maximum(strikes[None, :] - A[1, :, None], 0.0)))
        gp.append(0.5 * disc * (np.maximum(strikes[None, :] - G[0, :, None], 0.0) + np.maximum(strikes[None, :] - G[1, :, None], 0.0)))
    ap, gp = np.vstack(ap), np.vstack(gp)
    out = []
    for i, K in enumerate(strikes):
        est = ap[:, i] - gp[:, i] + geom_ex[i]
        out.append(dict(strike=float(K), mean=float(est.mean()), se=float(est.std(ddof=1) / math.sqrt(len(est))),
                        raw_mean=float(ap[:, i].mean()), raw_se=float(ap[:, i].std(ddof=1) / math.sqrt(len(ap)))))
    return out


def probe_failure_regimes():
    m12 = tuple(k / 12.0 for k in range(1, 13))
    cases = [
        ("feller-0.02", Heston(100, 0.0, 0.0, 0.04, 0.5, 0.02, 1.0, -0.8), m12, dict(frequency=800.0, variance_nodes=48)),
        ("feller-0.01", Heston(100, 0.0, 0.0, 0.04, 0.5, 0.01, 1.0, -0.8), m12, dict(frequency=800.0, variance_nodes=48)),
        ("feller-15", Heston(100, 0.03, 0.0, 0.04, 3.0, 0.04, 0.1265, -0.7), m12, dict(frequency=400.0, variance_nodes=48)),
        ("feller-40", Heston(100, 0.03, 0.0, 0.04, 4.0, 0.04, 0.0894, -0.7), m12, dict(frequency=400.0, variance_nodes=48)),
        ("rho-neg95", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.95), m12, dict(frequency=800.0, variance_nodes=48)),
        ("rho-neg99", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.99), m12, dict(frequency=800.0, variance_nodes=48)),
        ("daily-5-default", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), tuple(k / 252.0 for k in range(1, 6)), dict(frequency=800.0, variance_nodes=48)),
        ("uneven-1d-1y", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), (1.0 / 365.0, 1.0), dict(frequency=800.0, variance_nodes=48)),
        ("daily-252", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), tuple(k / 252.0 for k in range(1, 253)), dict(frequency=400.0, variance_nodes=48)),
    ]
    rows = []
    for cid, m, ft, kw in cases:
        rec = dict(id=cid, feller=m.feller_ratio, rho=m.rho, m=len(ft), kw=kw)
        try:
            ref = heston_asian_put_references(m, ft, [100.0], **kw)
            mc = indep_heston_asian_mc(m, ft, [100.0], n_pairs=20000, steps_per_gap=max(4, int(round(30 * ft[-1] / len(ft)))), seed=9001)[0]
            rec.update(price=ref.prices[0], mass_error=ref.mass_error, forward_error=ref.forward_error,
                       mc_price=mc["mean"], mc_se=mc["se"], diff_vs_mc=ref.prices[0] - mc["mean"], error=None)
        except Exception as exc:
            rec.update(price=None, error=f"{type(exc).__name__}: {exc}")
        msg = rec["error"] or f"P={rec['price']:.6f} mass={rec['mass_error']:.1e}"
        print(f"  {cid:18s}: {msg}")
        rows.append(rec)
    return rows


def investigate_case_d():
    mod = Heston(100.0, 0.03, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711)
    strikes = [60.0, 80.0, 100.0, 120.0, 140.0]
    zk = {60.0: 42.5990, 80.0: 29.3698, 100.0: 18.2360, 120.0: 10.0565, 140.0: 4.9609}
    disc, kw = math.exp(-0.3), dict(half_range=5.0, frequency=400.0, variance_nodes=48)
    ft120 = tuple(k / 12.0 for k in range(1, 121))
    ft119 = tuple(k / 12.0 for k in range(1, 120))
    ft_e10 = tuple(10.0 * k / 119.0 for k in range(1, 120))
    ft_mid = tuple((k - 0.5) / 12.0 for k in range(1, 121))

    def to_calls(puts, all_times):
        fwd = 100.0 * float(np.mean(np.exp(0.03 * np.asarray(all_times))))
        return {K: p + disc * (fwd - K) for K, p in zip(strikes, puts)}

    p120 = heston_asian_put_references(mod, ft120, strikes, **kw).prices
    p121 = [(120.0 / 121.0) * p for p in heston_asian_put_references(mod, ft120, [(121 * K - 100) / 120 for K in strikes], **kw).prices]
    k0119 = [(120 * K - 100) / 119 for K in strikes]
    p0119 = [(119.0 / 120.0) * math.exp(-0.03 / 12.0) * p for p in heston_asian_put_references(mod, ft119, k0119, **kw).prices]
    pe10 = [(119.0 / 120.0) * p for p in heston_asian_put_references(mod, ft_e10, k0119, **kw).prices]
    pmid = [math.exp(-0.03 / 24.0) * p for p in heston_asian_put_references(mod, ft_mid, strikes, **kw).prices]
    convs = {
        "120_k=1..120": to_calls(p120, ft120),
        "121_k=0..120": to_calls(p121, (0.0,) + ft120),
        "120_k=0..119_T10": to_calls(p0119, (0.0,) + ft119),
        "120_0..10_step10/119": to_calls(pe10, (0.0,) + ft_e10),
        "120_midpoints_T10": to_calls(pmid, ft_mid),
    }
    return dict(
        quoted_calls=zk,
        conventions={n: {str(int(K)): v for K, v in d.items()} for n, d in convs.items()},
        max_abs_diff_vs_zk={n: max(abs(d[K] - zk[K]) for K in strikes) for n, d in convs.items()},
    )


def main():
    m12 = tuple(k / 12.0 for k in range(1, 13))
    part2 = {}
    for cid, mod, rec_p in [
        ("A", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), [0.259024981, 3.970886534, 18.038395652]),
        ("B", Heston(100, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711), [0.224265580, 3.368387966, 20.035456717]),
    ]:
        strikes = [80.0, 100.0, 120.0]
        mc20 = indep_heston_asian_mc(mod, m12, strikes, n_pairs=30000, steps_per_gap=20, seed=5000 + ord(cid))
        mc60 = indep_heston_asian_mc(mod, m12, strikes, n_pairs=40000, steps_per_gap=60, seed=6000 + ord(cid))
        ref_now = heston_asian_put_references(mod, m12, strikes)
        part2[cid] = [dict(strike=K, recorded=rec_p[i], rerun_ref=ref_now.prices[i], mc_20=mc20[i], mc_60=mc60[i],
                           z_60_vs_recorded=(mc60[i]["mean"] - rec_p[i]) / mc60[i]["se"]) for i, K in enumerate(strikes)]

    save_result(
        "results/verify-references-v1/stage5_heston_asian.json",
        "Stage 5: mcpricing/heston_asian_reference.py verification",
        ["mcpricing/heston_asian_reference.py", "benchmarks/verify_heston_asian.py", "benchmarks/verify_common.py"],
        dict(results=dict(
            partial_transform_vs_riccati=check_restricted_transform_vs_riccati(),
            partial_transform_vs_mc=check_restricted_transform_vs_mc(),
            independent_cases_AB=part2,
            failure_probes=probe_failure_regimes(),
            case_d_conventions=investigate_case_d(),
        )),
    )


if __name__ == "__main__":
    main()
