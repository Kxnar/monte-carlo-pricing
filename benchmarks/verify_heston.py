"""Stage 4: independent verification of mcpricing/heston.py.

Checks European and discrete geometric Asian puts against:
  1. Independent pole-free Riccati + scipy.integrate.quad (Lewis integral).
  2. QuantLib AnalyticHestonEngine / AnalyticDiscreteGeometricAveragePriceAsianHestonEngine.
  3. Brute-force fine-step full-truncation Euler MC (antithetic variates).
  4. Characteristic-function branch-cut scan and coalescing-root (d == 0) probe.
"""
from dataclasses import asdict
import math
from types import SimpleNamespace

import numpy as np
import QuantLib as ql

from mcpricing.heston import Heston, heston_geometric_put, log_geometric_transform
from benchmarks.verify_common import (
    euler_heston_batches,
    indep_heston_put_quad,
    indep_log_geom_cf,
    save_result,
)


def ql_heston_put(model, fixing_days, strike, xi_limit=200.0):
    dc = ql.Actual365Fixed()
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    r_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, model.rate, dc))
    q_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, model.dividend, dc))

    def make_proc(spot):
        return ql.HestonProcess(r_ts, q_ts, ql.QuoteHandle(ql.SimpleQuote(spot)),
                                model.v0, model.kappa, model.theta, model.xi, model.rho)

    payoff = ql.PlainVanillaPayoff(ql.Option.Put, strike)
    exercise = ql.EuropeanExercise(today + int(fixing_days[-1]))
    if len(fixing_days) == 1:
        opt = ql.VanillaOption(payoff, exercise)
        make_eng = lambda p: ql.AnalyticHestonEngine(ql.HestonModel(p), 1e-13, 100000)
    else:
        opt = ql.DiscreteAveragingAsianOption(
            ql.Average.Geometric, 1.0, 0, [today + int(d) for d in fixing_days], payoff, exercise
        )
        make_eng = lambda p: ql.AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(p, xi_limit)

    opt.setPricingEngine(make_eng(make_proc(model.spot)))
    price = opt.NPV()
    eps = 1e-4 * model.spot
    opt.setPricingEngine(make_eng(make_proc(model.spot + eps)))
    v_up = opt.NPV()
    opt.setPricingEngine(make_eng(make_proc(model.spot - eps)))
    v_dn = opt.NPV()
    return price, (v_up - v_dn) / (2.0 * eps)


def brute_force_heston_mc(model, fixing_times, strike, *, n_pairs=25000, substeps_per_year=1000, seed=20261225):
    gaps = np.diff(fixing_times, prepend=0.0)
    steps = [max(20, int(math.ceil(g * substeps_per_year))) for g in gaps]
    if sum(steps) > 4000:
        scale = 4000.0 / sum(steps)
        steps = [max(20, int(math.ceil(s * scale))) for s in steps]
    disc = math.exp(-model.rate * float(fixing_times[-1]))
    obs = np.concatenate([
        0.5 * disc * (np.maximum(strike - G[0], 0.0) + np.maximum(strike - G[1], 0.0))
        for _, G in euler_heston_batches(model, fixing_times, n_pairs=n_pairs, steps_per_gap=steps, seed=seed)
    ])
    return float(obs.mean()), float(obs.std(ddof=1) / math.sqrt(len(obs))), sum(steps)


def check_branch_cuts(model, fixing_times, u_max=80.0, n_pts=2000):
    u = np.linspace(0.0, u_max, n_pts)
    z = 0.5 + 1j * u
    phi = log_geometric_transform(model, fixing_times, z)
    sub = np.linspace(0, n_pts - 1, 40, dtype=int)
    diffs = [abs(phi[i] - indep_log_geom_cf(model, fixing_times, complex(z[i]))) for i in sub]
    idx = int(np.argmax(diffs))
    return float(diffs[idx]), float(u[sub[idx]])


def build_grid():
    m12 = [30, 61, 91, 122, 152, 182, 213, 243, 274, 304, 335, 365]
    q5y = [int(round(365 * k / 4)) for k in range(1, 21)]
    a10y = [365 * k for k in range(1, 11)]
    a20y = [365 * k for k in range(1, 21)]
    w52 = [int(round(365 * k / 52)) for k in range(1, 53)]
    specs = [
        ("eur-feller-ok", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), [365], 100.0, 200.0, True),
        ("eur-feller-violated", Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.0, -0.7), [365], 100.0, 500.0, True),
        ("eur-feller-extreme", Heston(100, 0.03, 0.0, 0.02, 0.3, 0.02, 1.5, -0.9), [365], 90.0, 1000.0, False),
        ("eur-long-10y", Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8), [3650], 100.0, 200.0, True),
        ("eur-long-20y", Heston(100, 0.04, 0.02, 0.04, 0.8, 0.05, 0.8, -0.85), [7300], 120.0, 200.0, False),
        ("eur-rho-neg95", Heston(100, 0.02, 0.0, 0.05, 1.5, 0.05, 0.7, -0.95), [365], 85.0, 500.0, False),
        ("eur-rho-neg99", Heston(100, 0.02, 0.0, 0.05, 1.5, 0.05, 0.7, -0.99), [365], 100.0, 1000.0, False),
        ("eur-neg-r-high-q", Heston(100, -0.02, 0.08, 0.06, 2.0, 0.06, 0.5, -0.6), [730], 80.0, 300.0, False),
        ("eur-deep-otm", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7), [365], 55.0, 300.0, False),
        ("eur-deep-itm", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7), [365], 160.0, 300.0, False),
        ("asian12-feller-ok", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7), m12, 100.0, 300.0, True),
        ("asian12-feller-violated", Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.0, -0.7), m12, 100.0, 800.0, True),
        ("asian12-rho-neg95", Heston(100, 0.03, 0.01, 0.05, 1.5, 0.05, 0.7, -0.95), m12, 95.0, 800.0, True),
        ("asian12-rho-neg99", Heston(100, 0.03, 0.01, 0.05, 1.5, 0.05, 0.7, -0.99), m12, 100.0, 1500.0, False),
        ("asian20-5y-feller-viol", Heston(100, 0.03, 0.01, 0.04, 0.7, 0.05, 0.9, -0.8), q5y, 100.0, 500.0, False),
        ("asian10-10y-long", Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8), a10y, 100.0, 300.0, False),
        ("asian20-20y-long", Heston(100, 0.04, 0.02, 0.04, 0.8, 0.05, 0.8, -0.85), a20y, 110.0, 300.0, False),
        ("asian52-weekly", Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.5, -0.7), w52, 100.0, 500.0, False),
        ("asian-uneven-1d-1y", Heston(100, 0.03, 0.0, 0.04, 1.5, 0.04, 0.6, -0.75), [1, 365], 100.0, 500.0, False),
        ("asian-neg-r-high-q", Heston(100, -0.02, 0.08, 0.06, 2.0, 0.06, 0.5, -0.6), m12, 90.0, 400.0, False),
        ("edge-short-1w-feller-viol", Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.2, -0.8), [7], 100.0, 2000.0, False),
        ("edge-v0-zero", Heston(100, 0.03, 0.0, 0.0, 1.5, 0.04, 0.5, -0.7), [365], 100.0, 2000.0, False),
        ("edge-v0-zero-feller-viol", Heston(100, 0.03, 0.0, 0.0, 0.5, 0.02, 1.5, -0.9), [30], 100.0, 2000.0, False),
    ]
    return [dict(id=i, model=m, days=d, strike=k, ql_xi=x, do_mc=mc) for i, m, d, k, x, mc in specs]


def probe_discriminant_zero():
    m = Heston(100.0, 0.03, 0.0, 0.04, 1.0, 0.04, 0.5, 0.0)
    a_crit = 0.5 * (1.0 + math.sqrt(17.0))
    code = log_geometric_transform(m, (1.0,), np.array([a_crit]))[0]
    ref = indep_log_geom_cf(m, (1.0,), complex(a_crit))
    return dict(a_crit=a_crit, code=str(code), is_nan=bool(np.isnan(code)),
                indep=float(ref.real), abs_diff=abs(float(code.real) - float(ref.real)) if not np.isnan(code) else None)


def main():
    rows = []
    for c in build_grid():
        m, days, K = c["model"], c["days"], c["strike"]
        ft = tuple(d / 365.0 for d in days)
        con = SimpleNamespace(strike=K, fixing_times=ft, maturity=ft[-1])
        rec = dict(id=c["id"], model=asdict(m), feller_ratio=m.feller_ratio, fixing_days=days, strike=K)
        try:
            r = heston_geometric_put(m, con)
            rec.update(heston_price=r.price, heston_delta=r.delta, heston_refinement=r.refinement,
                       heston_evals=r.evaluations, heston_error=None)
        except Exception as exc:
            rec.update(heston_price=None, heston_delta=None, heston_error=f"{type(exc).__name__}: {exc}")
        try:
            rec["ql_price"], rec["ql_delta"] = ql_heston_put(m, days, K, xi_limit=c["ql_xi"])
        except Exception as exc:
            rec.update(ql_price=None, ql_delta=None, ql_error=f"{type(exc).__name__}: {exc}")
        try:
            rec["quad_price"], rec["quad_delta"], rec["quad_err_p"], _ = indep_heston_put_quad(m, ft, K)
        except Exception as exc:
            rec.update(quad_price=None, quad_delta=None, quad_error=f"{type(exc).__name__}: {exc}")
        rec["cf_max_diff"], rec["cf_max_diff_u"] = check_branch_cuts(m, ft)
        if c["do_mc"]:
            rec["mc_price"], rec["mc_se"], rec["mc_steps"] = brute_force_heston_mc(m, ft, K)
            if rec["heston_price"] is not None:
                rec["mc_zscore"] = (rec["mc_price"] - rec["heston_price"]) / rec["mc_se"]
        if rec["heston_price"] is not None and rec["ql_price"] is not None:
            rec["diff_ql_price"] = abs(rec["heston_price"] - rec["ql_price"])
            rec["diff_ql_delta"] = abs(rec["heston_delta"] - rec["ql_delta"])
        if rec["heston_price"] is not None and rec["quad_price"] is not None:
            rec["diff_quad_price"] = abs(rec["heston_price"] - rec["quad_price"])
            rec["diff_quad_delta"] = abs(rec["heston_delta"] - rec["quad_delta"])
        rows.append(rec)
        print(f"{c['id']:28s} P={str(round(rec['heston_price'], 6)) if rec['heston_price'] is not None else 'FAIL':>10s} "
              f"dQ={rec.get('diff_quad_price', float('nan')):.2e} dQL={rec.get('diff_ql_price', float('nan')):.2e}")

    disc_probe = probe_discriminant_zero()
    print("Discriminant d==0 probe:", disc_probe)
    save_result(
        "results/verify-references-v1/stage4_heston.json",
        "Stage 4: mcpricing/heston.py verification",
        ["mcpricing/heston.py", "benchmarks/verify_heston.py", "benchmarks/verify_common.py"],
        dict(cases=rows, discriminant_zero_probe=disc_probe),
        extra_meta=dict(quantlib=ql.__version__, mc_seed=20261225),
    )


if __name__ == "__main__":
    main()
