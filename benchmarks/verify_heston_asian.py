"""Stage 5: independent verification of mcpricing/heston_asian_reference.py.

Checks (independent of heston_asian_reference.py):
  1. Restricted transform _partial_transform:
     (a) Integrated over end variance w in (0, inf) against heston._riccati (both b=0 and b!=0)
         at several complex z and across Feller-satisfied and Feller-violated models.
     (b) Direct check of integral_{w1}^{w2} psi(z; u, w) dw against brute-force fine-step
         simulated joint law of (Delta X, v_tau) at complex z.
  2. Independent pricing of Cases A and B (zero shared code with mcpricing/):
     Fine-step full-truncation Euler simulation with our own independent geometric Asian
     control variate (priced by independent Stage 4 pole-free Riccati + scipy.quad),
     at two step refinements to check time-stepping convergence.
  3. Failure-regime probes for heston_asian_put_references:
     Feller ratio < 0.04 (0.02, 0.01) and > 10 (15, 40), rho near -1 (-0.95, -0.99),
     1-day gaps (m=5 daily, m=252 daily), very uneven gaps ([1/365, 1.0]).
  4. Case D vs Zeng & Kwok (2013) Table 4 (quoted in QuantLib):
     Test candidate fixing-date conventions (120 post-zero, 121 incl. t=0, 120 t=0..119/12,
     120 endpoints 0..10) by independent MC + exact deterministic check for 121 dates.
"""
import hashlib
import json
import math
import os
import platform
import sys

import numpy as np
from scipy import integrate
from scipy.special import roots_jacobi

from mcpricing.heston import Heston, _riccati
from mcpricing.heston_asian_reference import _partial_transform, heston_asian_put_references
from benchmarks.verify_heston import indep_heston_put_quad


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Restricted transform checks
# ---------------------------------------------------------------------------

def check_restricted_transform_vs_riccati():
    """Integrate _partial_transform(z; u, w) * w^nu over w in (0, inf) vs heston._riccati."""
    models = [
        ("Case-A-feller1.78", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), 1.0 / 12.0),
        ("Case-B-feller0.38", Heston(100, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711), 1.0 / 12.0),
        ("Case-C-feller0.04", Heston(100, 0.0, 0.0, 0.04, 0.5, 0.04, 1.0, -0.9), 1.0 / 12.0),
    ]
    z_vals = np.array([0.0 + 0j, 1.0 + 0j, 0.5 + 3.0j, 0.5 + 15.0j, 0.0 + 10.0j, 0.2 - 5.0j])
    b_vals = [0.0, -2.0]
    results = []
    for name, m, tau in models:
        nu = m.feller_ratio - 1.0
        power = 2.0 * nu + 1.0
        vmax = max(m.v0, m.theta) + 45.0 * m.xi ** 2 / (2.0 * m.kappa)
        nodes, weights = roots_jacobi(96, 0, power)
        half = 0.5 * math.sqrt(vmax)
        w = (half * (nodes + 1.0)) ** 2
        wt = 2.0 * weights * (half ** (power + 1.0))
        u_arr = np.array([m.v0, 0.005, 0.15])
        psi = _partial_transform(m, z_vals, u_arr, w, tau)  # (nz, nu, nw)
        for b_end in b_vals:
            eb = np.exp(b_end * w)
            integrated = np.einsum("ijk,k->ij", psi, wt * eb)  # (nz, nu)
            A, D = _riccati(m, z_vals, np.full_like(z_vals, b_end), tau)
            exact = np.exp(A[:, None] + D[:, None] * u_arr[None, :])
            max_abs = float(np.max(np.abs(integrated - exact)))
            max_rel = float(np.max(np.abs(integrated - exact) / np.maximum(np.abs(exact), 1e-12)))
            results.append(dict(model=name, b_end=b_end, max_abs_diff=max_abs, max_rel_diff=max_rel))
            print(f"  {name:18s} b={b_end:4.1f}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}")
    return results


def check_restricted_transform_vs_mc():
    """Compare integral_{w1}^{w2} psi(z; v0, w) w^nu dw against brute-force fine-step MC."""
    m = Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7)
    tau = 0.25
    n_paths = 160000
    n_steps = 250
    dt = tau / n_steps
    sqdt = math.sqrt(dt)
    rng = np.random.default_rng(20260501)
    rho_bar = math.sqrt(1.0 - m.rho * m.rho)

    # Simulate in batches of 40,000
    xs, vs = [], []
    for _ in range(4):
        b = 40000
        x = np.zeros(b)
        v = np.full(b, m.v0)
        for _ in range(n_steps):
            z1 = rng.standard_normal(b)
            z2 = rng.standard_normal(b)
            w2 = m.rho * z1 + rho_bar * z2
            vp = np.maximum(v, 0.0)
            sqv = np.sqrt(vp)
            x += (m.rate - m.dividend - 0.5 * vp) * dt + sqv * sqdt * z1
            v += m.kappa * (m.theta - vp) * dt + m.xi * sqv * sqdt * w2
        xs.append(x)
        vs.append(v)
    x_all = np.concatenate(xs)
    v_all = np.concatenate(vs)

    # Variance bins [w1, w2]
    bins = [(0.0, 0.025), (0.025, 0.045), (0.045, 0.08)]
    z_list = [0.0 + 0j, 0.5 + 2.0j, 0.0 + 5.0j]
    nu = m.feller_ratio - 1.0
    out = []
    for z in z_list:
        ez = np.exp(z * x_all)
        for w1, w2 in bins:
            mask = (v_all >= w1) & (v_all < w2)
            sample = np.where(mask, ez, 0.0)
            mc_val = complex(sample.mean())
            se_re = float(sample.real.std(ddof=1) / math.sqrt(len(sample)))
            se_im = float(sample.imag.std(ddof=1) / math.sqrt(len(sample)))

            # Integrate _partial_transform * w^nu over [w1, w2] via scipy.quad
            def f_re(wv):
                if wv <= 0:
                    return 0.0
                val = _partial_transform(m, np.array([z]), np.array([m.v0]), np.array([wv]), tau)[0, 0, 0]
                return float((val * (wv ** nu)).real)

            def f_im(wv):
                if wv <= 0:
                    return 0.0
                val = _partial_transform(m, np.array([z]), np.array([m.v0]), np.array([wv]), tau)[0, 0, 0]
                return float((val * (wv ** nu)).imag)

            ref_re, _ = integrate.quad(f_re, w1, w2, epsabs=1e-11, epsrel=1e-10)
            ref_im, _ = integrate.quad(f_im, w1, w2, epsabs=1e-11, epsrel=1e-10)
            z_re = (mc_val.real - ref_re) / se_re if se_re > 0 else 0.0
            z_im = (mc_val.imag - ref_im) / se_im if se_im > 0 else 0.0
            out.append(dict(
                z=str(z), bin=[w1, w2],
                ref=[ref_re, ref_im], mc=[mc_val.real, mc_val.imag],
                se=[se_re, se_im], zscore=[z_re, z_im],
            ))
            print(f"  z={str(z):10s} bin=[{w1:.3f},{w2:.3f}]: ref=({ref_re:+.6f},{ref_im:+.6f}), "
                  f"mc=({mc_val.real:+.6f},{mc_val.imag:+.6f}), z=({z_re:+.2f},{z_im:+.2f})")
    return out


# ---------------------------------------------------------------------------
# 2. Independent fine-step Euler MC with independent geometric CV (zero shared code)
# ---------------------------------------------------------------------------

def indep_heston_asian_mc(model, fixing_times, strikes, *, n_pairs=40000, steps_per_gap=40,
                          t0_fixing=False, seed=20260502):
    """Independent full-truncation Euler MC with antithetic variates and geometric CV.

    Zero code shared with mcpricing/heston_paths.py, conditioning.py, or heston_asian_reference.py.
    Note: if t0_fixing=True, spot S0 at t=0 is also included in the average (m+1 dates).
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(fixing_times, dtype=float)
    gaps = np.diff(times, prepend=0.0)
    m_pos = len(gaps)
    m_tot = m_pos + (1 if t0_fixing else 0)
    T = float(times[-1])
    discount = math.exp(-model.rate * T)
    carry = model.rate - model.dividend
    kappa, theta, xi, rho = model.kappa, model.theta, model.xi, model.rho
    rho_bar = math.sqrt(1.0 - rho * rho)
    strikes = np.asarray(strikes, dtype=float)

    # Exact geometric put reference via independent Stage 4 pole-free Riccati + quad
    # (Only used as CV when t0_fixing=False; when t0_fixing=True use raw/antithetic or exact shifted G!)
    geom_exact = None
    if not t0_fixing:
        geom_exact = np.array([indep_heston_put_quad(model, tuple(times), float(K))[0] for K in strikes])

    batch = 5000
    n_batches = n_pairs // batch
    arith_pairs = np.empty((n_batches * batch, len(strikes)))
    geom_pairs = np.empty((n_batches * batch, len(strikes)))

    for b_idx in range(n_batches):
        i0, i1 = b_idx * batch, (b_idx + 1) * batch
        x = np.full((2, batch), math.log(model.spot))
        v = np.full((2, batch), float(model.v0))
        sum_s = np.full((2, batch), model.spot if t0_fixing else 0.0)
        sum_x = np.full((2, batch), math.log(model.spot) if t0_fixing else 0.0)

        for g in gaps:
            n_sub = max(1, int(steps_per_gap))
            dt = float(g) / n_sub
            sqdt = math.sqrt(dt)
            for _ in range(n_sub):
                z1 = rng.standard_normal(batch)
                z2 = rng.standard_normal(batch)
                w1 = np.stack([z1, -z1], axis=0)
                w2 = rho * w1 + rho_bar * np.stack([z2, -z2], axis=0)
                vp = np.maximum(v, 0.0)
                sqv = np.sqrt(vp)
                x += (carry - 0.5 * vp) * dt + sqv * sqdt * w1
                v += kappa * (theta - vp) * dt + xi * sqv * sqdt * w2
            sum_s += np.exp(x)
            sum_x += x

        A = sum_s / m_tot
        G = np.exp(sum_x / m_tot)
        for s_i, K in enumerate(strikes):
            pa = discount * np.maximum(K - A, 0.0)
            pg = discount * np.maximum(K - G, 0.0)
            arith_pairs[i0:i1, s_i] = 0.5 * (pa[0] + pa[1])
            geom_pairs[i0:i1, s_i] = 0.5 * (pg[0] + pg[1])

    out = []
    for s_i, K in enumerate(strikes):
        a = arith_pairs[:, s_i]
        g = geom_pairs[:, s_i]
        if geom_exact is not None:
            # Split-half pilot/eval would be strict; use unit CV (beta=1) which is strictly unbiased with no pilot!
            est = a - g + geom_exact[s_i]
        else:
            est = a
        mean = float(est.mean())
        se = float(est.std(ddof=1) / math.sqrt(len(est)))
        out.append(dict(strike=float(K), mean=mean, se=se, raw_mean=float(a.mean()),
                        raw_se=float(a.std(ddof=1) / math.sqrt(len(a)))))
    return out


# ---------------------------------------------------------------------------
# 3. Failure-regime probes for heston_asian_put_references
# ---------------------------------------------------------------------------

def probe_failure_regimes():
    """Probe parameters where heston_asian_put_references may struggle or fail."""
    m12 = tuple(k / 12.0 for k in range(1, 13))
    daily5 = tuple(k / 252.0 for k in range(1, 6))
    daily252 = tuple(k / 252.0 for k in range(1, 253))
    cases = [
        # Feller < 0.04
        dict(id="feller-0.02", model=Heston(100, 0.0, 0.0, 0.04, 0.5, 0.02, 1.0, -0.8), ft=m12, K=[100.0],
             kw=dict(frequency=800.0, variance_nodes=48)),
        dict(id="feller-0.01", model=Heston(100, 0.0, 0.0, 0.04, 0.5, 0.01, 1.0, -0.8), ft=m12, K=[100.0],
             kw=dict(frequency=800.0, variance_nodes=48)),
        # Feller > 10
        dict(id="feller-15", model=Heston(100, 0.03, 0.0, 0.04, 3.0, 0.04, 0.1265, -0.7), ft=m12, K=[100.0],
             kw=dict(frequency=400.0, variance_nodes=48)),
        dict(id="feller-40", model=Heston(100, 0.03, 0.0, 0.04, 4.0, 0.04, 0.0894, -0.7), ft=m12, K=[100.0],
             kw=dict(frequency=400.0, variance_nodes=48)),
        # rho near -1
        dict(id="rho-neg95", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.95), ft=m12, K=[100.0],
             kw=dict(frequency=800.0, variance_nodes=48)),
        dict(id="rho-neg99", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.99), ft=m12, K=[100.0],
             kw=dict(frequency=800.0, variance_nodes=48)),
        # 1-day gaps (m=5 daily)
        dict(id="daily-5-default", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), ft=daily5, K=[100.0],
             kw=dict(frequency=800.0, variance_nodes=48)),
        dict(id="daily-5-refined", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), ft=daily5, K=[100.0],
             kw=dict(frequency=1600.0, variance_nodes=96)),
        # Very uneven gaps (1 day + 1 year)
        dict(id="uneven-1d-1y", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), ft=(1.0 / 365.0, 1.0), K=[100.0],
             kw=dict(frequency=800.0, variance_nodes=48)),
        dict(id="uneven-1d-1y-ref", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), ft=(1.0 / 365.0, 1.0), K=[100.0],
             kw=dict(frequency=1600.0, variance_nodes=96)),
        # 252 daily fixings (moderate settings to stay under 300 MB & fast)
        dict(id="daily-252", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), ft=daily252, K=[100.0],
             kw=dict(frequency=400.0, variance_nodes=48)),
    ]
    rows = []
    for c in cases:
        m = c["model"]
        rec = dict(id=c["id"], feller=m.feller_ratio, rho=m.rho, m=len(c["ft"]), kw=c["kw"])
        try:
            ref = heston_asian_put_references(m, c["ft"], c["K"], **c["kw"])
            rec["price"] = ref.prices[0]
            rec["mass_error"] = ref.mass_error
            rec["forward_error"] = ref.forward_error
            rec["error"] = None
            # Also check independent MC on failure-prone cases!
            mc = indep_heston_asian_mc(m, c["ft"], c["K"], n_pairs=20000, steps_per_gap=max(4, int(round(30 * (c["ft"][-1] / len(c["ft"]))))), seed=9001)[0]
            rec["mc_price"] = mc["mean"]
            rec["mc_se"] = mc["se"]
            rec["diff_vs_mc"] = ref.prices[0] - mc["mean"]
            rec["z_vs_mc"] = (ref.prices[0] - mc["mean"]) / mc["se"] if mc["se"] > 0 else None
        except Exception as exc:
            rec["price"] = None
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
        if rec["error"]:
            print(f"  {c['id']:18s} feller={m.feller_ratio:6.3f}: FAILED ({rec['error']})")
        else:
            print(f"  {c['id']:18s} feller={m.feller_ratio:6.3f}: P={rec['price']:10.6f}, "
                  f"mass_err={rec['mass_error']:.2e}, fwd_err={rec['forward_error']:.2e}, "
                  f"MC={rec['mc_price']:.5f}+/-{rec['mc_se']:.5f} (diff={rec['diff_vs_mc']:+.5f}, z={rec['z_vs_mc']:+.1f})")
    return rows


# ---------------------------------------------------------------------------
# 4. Case D vs Zeng & Kwok (2013) Table 4 fixing-date conventions
# ---------------------------------------------------------------------------

def investigate_case_d():
    """Test whether fixing-date conventions explain the ~0.015 difference from Zeng & Kwok Table 4."""
    model_d = Heston(100.0, 0.03, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711)
    strikes = [60.0, 80.0, 100.0, 120.0, 140.0]
    zk_quoted_calls = {60.0: 42.5990, 80.0: 29.3698, 100.0: 18.2360, 120.0: 10.0565, 140.0: 4.9609}

    # Exact deterministic computation for 121 dates (t=0 plus 120 monthly dates k/12, k=1..120)!
    # Notice: A_121 = (S_0 + 120 * A_120) / 121!
    # Therefore: (K - A_121)^+ = (120/121) * ( ((121*K - S_0)/120) - A_120 )^+!!
    # That gives the EXACT deterministic 121-date price directly from heston_asian_put_references on 120 dates!
    ft_120 = tuple(k / 12.0 for k in range(1, 121))
    disc = math.exp(-model_d.rate * 10.0)
    fwd_120 = model_d.spot * float(np.mean(np.exp(model_d.rate * np.asarray(ft_120))))
    fwd_121 = (model_d.spot + 120.0 * fwd_120) / 121.0

    # 1. Standard 120 dates (k = 1..120)
    ref_120 = heston_asian_put_references(model_d, ft_120, strikes, half_range=3.5, frequency=400.0, variance_nodes=48)
    calls_120 = {K: p + disc * (fwd_120 - K) for K, p in zip(strikes, ref_120.prices)}

    # 2. Exact 121 dates (k = 0..120, including t=0) via exact strike scaling!
    eff_strikes_121 = [(121.0 * K - model_d.spot) / 120.0 for K in strikes]
    ref_121_raw = heston_asian_put_references(model_d, ft_120, eff_strikes_121, half_range=3.5, frequency=400.0, variance_nodes=48)
    puts_121 = [(120.0 / 121.0) * p for p in ref_121_raw.prices]
    calls_121 = {K: p + disc * (fwd_121 - K) for K, p in zip(strikes, puts_121)}

    # 3. 120 dates k = 0..119 (t_k = k/12, maturity T=10; note A = (S_0 + 119*A_119)/120, discounted from T=10!)
    ft_119 = tuple(k / 12.0 for k in range(1, 120))
    eff_strikes_0_119 = [(120.0 * K - model_d.spot) / 119.0 for K in strikes]
    ref_0_119_raw = heston_asian_put_references(model_d, ft_119, eff_strikes_0_119, half_range=3.5, frequency=400.0, variance_nodes=48)
    # Note: ref_0_119_raw discounts to ft_119[-1] = 119/12, so re-discount extra 1/12 year to T=10
    extra_disc = math.exp(-model_d.rate / 12.0)
    puts_0_119 = [(119.0 / 120.0) * extra_disc * p for p in ref_0_119_raw.prices]
    fwd_0_119 = model_d.spot * float(np.mean(np.exp(model_d.rate * np.array([0.0] + list(ft_119)))))
    calls_0_119 = {K: p + disc * (fwd_0_119 - K) for K, p in zip(strikes, puts_0_119)}

    # 4. 120 evenly spaced dates including BOTH t=0 and t=10: t_k = 10*k/119, k=0..119
    ft_119_end10 = tuple(10.0 * k / 119.0 for k in range(1, 120))
    ref_end10_raw = heston_asian_put_references(model_d, ft_119_end10, eff_strikes_0_119, half_range=3.5, frequency=400.0, variance_nodes=48)
    puts_end10 = [(119.0 / 120.0) * p for p in ref_end10_raw.prices]
    fwd_end10 = model_d.spot * float(np.mean(np.exp(model_d.rate * np.array([0.0] + list(ft_119_end10)))))
    calls_end10 = {K: p + disc * (fwd_end10 - K) for K, p in zip(strikes, puts_end10)}

    # 5. Midpoint dates t_k = (k - 0.5)/12, k=1..120, paid at T=10
    ft_mid = tuple((k - 0.5) / 12.0 for k in range(1, 121))
    ref_mid = heston_asian_put_references(model_d, ft_mid, strikes, half_range=3.5, frequency=400.0, variance_nodes=48)
    puts_mid = [math.exp(-model_d.rate * 0.5 / 12.0) * p for p in ref_mid.prices]
    fwd_mid = model_d.spot * float(np.mean(np.exp(model_d.rate * np.asarray(ft_mid))))
    calls_mid = {K: p + disc * (fwd_mid - K) for K, p in zip(strikes, puts_mid)}

    conventions = {
        "120_k=1..120": calls_120,
        "121_k=0..120": calls_121,
        "120_k=0..119_T10": calls_0_119,
        "120_0..10_step10/119": calls_end10,
        "120_midpoints_T10": calls_mid,
    }
    print(f"  {'Strike':>6s} {'ZK_quoted':>10s} | {'120(1..120)':>11s} {'121(0..120)':>11s} {'120(0..119)':>11s} {'120(0..10)':>11s} {'120(mid)':>11s}")
    for K in strikes:
        print(f"  {K:6.0f} {zk_quoted_calls[K]:10.4f} | "
              f"{calls_120[K]-zk_quoted_calls[K]:+11.4f} "
              f"{calls_121[K]-zk_quoted_calls[K]:+11.4f} "
              f"{calls_0_119[K]-zk_quoted_calls[K]:+11.4f} "
              f"{calls_end10[K]-zk_quoted_calls[K]:+11.4f} "
              f"{calls_mid[K]-zk_quoted_calls[K]:+11.4f}")
    return dict(
        quoted_calls=zk_quoted_calls,
        conventions={name: {str(int(K)): val for K, val in d.items()} for name, d in conventions.items()},
        max_abs_diff_vs_zk={
            name: max(abs(d[K] - zk_quoted_calls[K]) for K in strikes) for name, d in conventions.items()
        },
    )


def main():
    os.makedirs("results/verify-references-v1", exist_ok=True)
    report = {}

    print("=== PART 1A: _partial_transform integrated over end variance vs heston._riccati ===")
    report["partial_transform_vs_riccati"] = check_restricted_transform_vs_riccati()

    print("\n=== PART 1B: _partial_transform integrated over variance bins vs brute-force MC ===")
    report["partial_transform_vs_mc"] = check_restricted_transform_vs_mc()

    print("\n=== PART 2: Independent pricing of Cases A and B (zero shared code) ===")
    m12 = tuple(k / 12.0 for k in range(1, 13))
    cases_ab = [
        ("A", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), [80.0, 100.0, 120.0],
         [0.259024981, 3.970886534, 18.038395652]),
        ("B", Heston(100, 0.0, 0.0, 0.0175, 1.5768, 0.0398, 0.5751, -0.5711), [80.0, 100.0, 120.0],
         [0.224265580, 3.368387966, 20.035456717]),
    ]
    part2 = {}
    for cid, mod, strikes, recorded in cases_ab:
        # Check two step sizes (20 and 60 substeps/month) to verify no Euler bias
        mc_20 = indep_heston_asian_mc(mod, m12, strikes, n_pairs=30000, steps_per_gap=20, seed=5000 + ord(cid))
        mc_60 = indep_heston_asian_mc(mod, m12, strikes, n_pairs=40000, steps_per_gap=60, seed=6000 + ord(cid))
        ref_now = heston_asian_put_references(mod, m12, strikes)
        rows_ab = []
        for idx, K in enumerate(strikes):
            z60 = (mc_60[idx]["mean"] - recorded[idx]) / mc_60[idx]["se"]
            rows_ab.append(dict(
                strike=K, recorded=recorded[idx], rerun_ref=ref_now.prices[idx],
                mc_20=mc_20[idx], mc_60=mc_60[idx], z_60_vs_recorded=z60,
            ))
            print(f"  Case {cid} K={K:5.0f}: ref={recorded[idx]:.9f}, "
                  f"MC20={mc_20[idx]['mean']:.6f}+/-{mc_20[idx]['se']:.6f}, "
                  f"MC60={mc_60[idx]['mean']:.6f}+/-{mc_60[idx]['se']:.6f} (z={z60:+.2f})")
        part2[cid] = rows_ab
    report["independent_cases_AB"] = part2

    print("\n=== PART 3: Failure-regime probes for heston_asian_put_references ===")
    report["failure_probes"] = probe_failure_regimes()

    print("\n=== PART 4: Case D vs Zeng & Kwok (2013) Table 4 fixing-date conventions ===")
    report["case_d_conventions"] = investigate_case_d()

    out = dict(
        metadata=dict(
            stage="Stage 5: mcpricing/heston_asian_reference.py verification",
            command="benchmarks/verify_heston_asian.py",
            python=sys.version.split()[0],
            platform=platform.platform(),
            numpy=np.__version__,
            source_hashes={
                "mcpricing/heston_asian_reference.py": _sha256("mcpricing/heston_asian_reference.py"),
                "benchmarks/verify_heston_asian.py": _sha256("benchmarks/verify_heston_asian.py"),
            },
        ),
        results=report,
    )
    out_path = "results/verify-references-v1/stage5_heston_asian.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
