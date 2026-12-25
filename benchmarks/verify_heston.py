"""Stage 4: independent verification of mcpricing/heston.py.

Checks mcpricing/heston.py against:
  1. Independent pole-free Riccati + scipy.integrate.quad (Lewis integral).
  2. QuantLib AnalyticHestonEngine (European) and
     AnalyticDiscreteGeometricAveragePriceAsianHestonEngine (discrete geometric Asian).
  3. Brute-force fine-step full-truncation Euler Monte Carlo (antithetic variates).
  4. Branch-cut continuity scan of log_geometric_transform and edge-case probes
     (v0 = 0, discriminant d = 0, very short/long maturities, Feller violations,
     strong negative correlation, uneven fixing gaps).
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
from scipy import integrate
import QuantLib as ql

from mcpricing.heston import Heston, heston_geometric_put, log_geometric_transform


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Independent Riccati (pole-free, step-subdivided) + scipy.integrate.quad
# ---------------------------------------------------------------------------

def _indep_riccati_step(model, s, w, tau):
    """Single-interval affine coefficients (C, D) via pole-free exponential form."""
    kappa, theta, xi, rho = model.kappa, model.theta, model.xi, model.rho
    beta = kappa - rho * xi * s
    alpha = 0.5 * s * (s - 1.0)
    disc = beta * beta - 2.0 * xi * xi * alpha
    gamma = np.sqrt(disc)
    if gamma.real < 0:
        gamma = -gamma

    # For w == 0 (European or last fixing), |g| < 1 when Re(beta) > 0, or single step is safe if Re(A) > 0;
    # subdivide only if w != 0 and |gamma|*tau is moderate (avoiding huge n_sub when quad probes u -> inf).
    if w == 0.0:
        n_sub = 1
    else:
        n_sub = min(64, max(1, int(math.ceil(abs(gamma) * tau / 1.0))))
    dt = tau / n_sub
    C_total = 0.0 + 0.0j
    D = complex(w)
    for _ in range(n_sub):
        if abs(gamma) < 1e-12:
            # Degenerate root gamma -> 0 limit: (1 - e^{-gamma dt}) / gamma -> dt
            A_val = 1.0 + 0.5 * (beta - xi * xi * D) * dt
            num = D * (2.0 - beta * dt) + 2.0 * alpha * dt
            D = num / (2.0 * A_val)
            C_total += (model.rate - model.dividend) * s * dt + kappa * theta * (
                (beta / (xi * xi)) * dt - (2.0 / (xi * xi)) * np.log(A_val)
            )
        else:
            e = np.exp(-gamma * dt)
            one_m_e = -np.expm1(-gamma * dt)
            A_val = 0.5 * (1.0 + e) + 0.5 * ((beta - xi * xi * D) / gamma) * one_m_e
            num = D * (gamma * (1.0 + e) - beta * one_m_e) + 2.0 * alpha * one_m_e
            D = num / (2.0 * gamma * A_val)
            C_total += (model.rate - model.dividend) * s * dt + kappa * theta * (
                ((beta - gamma) / (xi * xi)) * dt - (2.0 / (xi * xi)) * np.log(A_val)
            )
    return C_total, D


def indep_log_geom_cf(model, fixing_times, s):
    """Independent E[(G / S_0)^s] via backward Riccati recursion."""
    gaps = np.diff(fixing_times, prepend=0.0)
    m = len(gaps)
    C, D = 0.0 + 0.0j, 0.0 + 0.0j
    for k in range(m - 1, -1, -1):
        sk = s * (m - k) / m
        step_C, D = _indep_riccati_step(model, sk, D, float(gaps[k]))
        C += step_C
    return np.exp(C + D * model.v0)


def indep_heston_put_quad(model, fixing_times, strike):
    """Independent Lewis integral via scipy.integrate.quad (epsabs=1e-13, epsrel=1e-12)."""
    k = math.log(strike / model.spot)
    front = math.sqrt(model.spot * strike) / math.pi
    T = float(fixing_times[-1])
    discount = math.exp(-model.rate * T)

    def integrand_price(u):
        phi = indep_log_geom_cf(model, fixing_times, 0.5 + 1j * u)
        return (np.exp(-1j * u * k) * phi / (u * u + 0.25)).real

    def integrand_slope(u):
        phi = indep_log_geom_cf(model, fixing_times, 0.5 + 1j * u)
        val = np.exp(-1j * u * k) * phi / (u * u + 0.25)
        return ((0.5 + 1j * u) * val).real

    val_p, err_p = integrate.quad(integrand_price, 0.0, np.inf, epsabs=1e-12, epsrel=1e-11, limit=250)
    val_d, err_d = integrate.quad(integrand_slope, 0.0, np.inf, epsabs=1e-12, epsrel=1e-11, limit=250)
    price = discount * (strike - front * val_p)
    delta = -discount * front * val_d / model.spot
    return price, delta, err_p, err_d


# ---------------------------------------------------------------------------
# 2. QuantLib reference
# ---------------------------------------------------------------------------

def ql_heston_put(model, fixing_days, strike, xi_limit=200.0):
    """QuantLib AnalyticHestonEngine (m=1) or AnalyticDiscreteGeometricAveragePriceAsianHestonEngine."""
    dc = ql.Actual365Fixed()
    cal = ql.NullCalendar()
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today

    spot_h = ql.QuoteHandle(ql.SimpleQuote(model.spot))
    r_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, model.rate, dc))
    q_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, model.dividend, dc))
    process = ql.HestonProcess(r_ts, q_ts, spot_h, model.v0, model.kappa, model.theta, model.xi, model.rho)
    ql_model = ql.HestonModel(process)

    payoff = ql.PlainVanillaPayoff(ql.Option.Put, strike)
    maturity_date = today + int(fixing_days[-1])
    exercise = ql.EuropeanExercise(maturity_date)

    if len(fixing_days) == 1:
        option = ql.VanillaOption(payoff, exercise)
        # Adaptive Gauss-Lobatto integration in QuantLib for highest precision
        engine = ql.AnalyticHestonEngine(ql_model, 1e-13, 100000)
        option.setPricingEngine(engine)
        price = option.NPV()
        # Central finite-difference delta via spot quote bump
        eps = 1e-4 * model.spot
        q_up = ql.SimpleQuote(model.spot + eps)
        q_dn = ql.SimpleQuote(model.spot - eps)
        p_up = ql.HestonProcess(r_ts, q_ts, ql.QuoteHandle(q_up), model.v0, model.kappa, model.theta, model.xi, model.rho)
        p_dn = ql.HestonProcess(r_ts, q_ts, ql.QuoteHandle(q_dn), model.v0, model.kappa, model.theta, model.xi, model.rho)
        option.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(p_up), 1e-13, 100000))
        v_up = option.NPV()
        option.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(p_dn), 1e-13, 100000))
        v_dn = option.NPV()
        delta = (v_up - v_dn) / (2.0 * eps)
        return price, delta
    else:
        dates = [today + int(d) for d in fixing_days]
        option = ql.DiscreteAveragingAsianOption(
            ql.Average.Geometric, 1.0, 0, dates, payoff, exercise
        )
        engine = ql.AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(process, xi_limit)
        option.setPricingEngine(engine)
        price = option.NPV()
        eps = 1e-4 * model.spot
        p_up = ql.HestonProcess(r_ts, q_ts, ql.QuoteHandle(ql.SimpleQuote(model.spot + eps)),
                                model.v0, model.kappa, model.theta, model.xi, model.rho)
        p_dn = ql.HestonProcess(r_ts, q_ts, ql.QuoteHandle(ql.SimpleQuote(model.spot - eps)),
                                model.v0, model.kappa, model.theta, model.xi, model.rho)
        option.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(p_up, xi_limit))
        v_up = option.NPV()
        option.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(p_dn, xi_limit))
        v_dn = option.NPV()
        delta = (v_up - v_dn) / (2.0 * eps)
        return price, delta


# ---------------------------------------------------------------------------
# 3. Brute-force fine-step full-truncation Euler MC (antithetic, batched)
# ---------------------------------------------------------------------------

def brute_force_heston_mc(model, fixing_times, strike, *, n_pairs=25000, substeps_per_year=1000, seed=20261225):
    """Independent full-truncation Euler Heston simulation with antithetic variates.

    One independent observation is the average of an antithetic pair of paths.
    """
    rng = np.random.default_rng(seed)
    gaps = np.diff(fixing_times, prepend=0.0)
    m = len(gaps)
    T = float(fixing_times[-1])
    discount = math.exp(-model.rate * T)
    carry = model.rate - model.dividend
    kappa, theta, xi, rho = model.kappa, model.theta, model.xi, model.rho
    rho_bar = math.sqrt(1.0 - rho * rho)

    steps_per_gap = [max(20, int(math.ceil(g * substeps_per_year))) for g in gaps]
    # Keep total steps per path <= 4000 (for 10y -> dt = 0.0025 yr)
    total_s = sum(steps_per_gap)
    if total_s > 4000:
        scale = 4000.0 / total_s
        steps_per_gap = [max(20, int(math.ceil(s * scale))) for s in steps_per_gap]

    batch_size = 5000
    pair_means = []
    remaining = n_pairs
    while remaining > 0:
        b = min(batch_size, remaining)
        remaining -= b
        # Simulate antithetic pair: shapes (2, b)
        x = np.full((2, b), math.log(model.spot), dtype=np.float64)
        v = np.full((2, b), float(model.v0), dtype=np.float64)
        sum_x = np.zeros((2, b), dtype=np.float64)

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

        G = np.exp(sum_x / m)
        payoffs = discount * np.maximum(strike - G, 0.0)
        pair_means.append(0.5 * (payoffs[0] + payoffs[1]))

    obs = np.concatenate(pair_means)
    mean = float(obs.mean())
    se = float(obs.std(ddof=1) / math.sqrt(len(obs)))
    return mean, se, sum(steps_per_gap)


# ---------------------------------------------------------------------------
# 4. Branch-cut continuity scan of log_geometric_transform
# ---------------------------------------------------------------------------

def check_branch_cut_continuity(model, fixing_times, u_max=80.0, n_pts=2000):
    """Check whether log_geometric_transform(0.5 + i u) matches indep_log_geom_cf
    and has no sudden phase jumps (branch-cut discontinuities) along u in [0, u_max]."""
    u_grid = np.linspace(0.0, u_max, n_pts)
    z_grid = 0.5 + 1j * u_grid
    phi_code = log_geometric_transform(model, fixing_times, z_grid)
    # Compare on a 40-point subsample against independent pole-free Riccati
    sub_idx = np.linspace(0, n_pts - 1, 40, dtype=int)
    max_cf_diff = 0.0
    max_cf_u = 0.0
    for idx in sub_idx:
        phi_ref = indep_log_geom_cf(model, fixing_times, complex(z_grid[idx]))
        diff = abs(phi_code[idx] - phi_ref)
        if diff > max_cf_diff:
            max_cf_diff = float(diff)
            max_cf_u = float(u_grid[idx])

    # Check consecutive phase jumps where |phi| > 1e-12
    mask = np.abs(phi_code) > 1e-12
    max_step_jump = 0.0
    if mask.sum() > 2:
        log_phi = np.log(phi_code[mask])
        d_imag = np.diff(log_phi.imag)
        # Wrap to (-pi, pi] to ignore normal 2*pi wraps, look for abnormal jumps in |phi| or phase
        ratios = phi_code[1:][mask[1:] & mask[:-1]] / phi_code[:-1][mask[1:] & mask[:-1]]
        max_step_jump = float(np.max(np.abs(ratios - 1.0))) if len(ratios) else 0.0
    return max_cf_diff, max_cf_u, max_step_jump


# ---------------------------------------------------------------------------
# Fixed prespecified experiment grid
# ---------------------------------------------------------------------------

def build_grid():
    monthly_1y = [30, 61, 91, 122, 152, 182, 213, 243, 274, 304, 335, 365]
    quarterly_5y = [int(round(365 * k / 4)) for k in range(1, 21)]
    annual_10y = [365 * k for k in range(1, 11)]
    annual_20y = [365 * k for k in range(1, 21)]
    weekly_1y = [int(round(365 * k / 52)) for k in range(1, 53)]
    return [
        # --- European (m=1) ---
        dict(id="eur-feller-ok", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7),
             days=[365], strike=100.0, ql_xi=200.0, do_mc=True),
        dict(id="eur-feller-violated", model=Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.0, -0.7),
             days=[365], strike=100.0, ql_xi=500.0, do_mc=True),
        dict(id="eur-feller-extreme", model=Heston(100, 0.03, 0.0, 0.02, 0.3, 0.02, 1.5, -0.9),
             days=[365], strike=90.0, ql_xi=1000.0, do_mc=False),
        dict(id="eur-long-10y", model=Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8),
             days=[3650], strike=100.0, ql_xi=200.0, do_mc=True),
        dict(id="eur-long-20y", model=Heston(100, 0.04, 0.02, 0.04, 0.8, 0.05, 0.8, -0.85),
             days=[7300], strike=120.0, ql_xi=200.0, do_mc=False),
        dict(id="eur-rho-neg95", model=Heston(100, 0.02, 0.0, 0.05, 1.5, 0.05, 0.7, -0.95),
             days=[365], strike=85.0, ql_xi=500.0, do_mc=False),
        dict(id="eur-rho-neg99", model=Heston(100, 0.02, 0.0, 0.05, 1.5, 0.05, 0.7, -0.99),
             days=[365], strike=100.0, ql_xi=1000.0, do_mc=False),
        dict(id="eur-neg-r-high-q", model=Heston(100, -0.02, 0.08, 0.06, 2.0, 0.06, 0.5, -0.6),
             days=[730], strike=80.0, ql_xi=300.0, do_mc=False),
        dict(id="eur-deep-otm", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7),
             days=[365], strike=55.0, ql_xi=300.0, do_mc=False),
        dict(id="eur-deep-itm", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.4, -0.7),
             days=[365], strike=160.0, ql_xi=300.0, do_mc=False),
        # --- Discrete Geometric Asian (m > 1) ---
        dict(id="asian12-feller-ok", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.3, -0.7),
             days=monthly_1y, strike=100.0, ql_xi=300.0, do_mc=True),
        dict(id="asian12-feller-violated", model=Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.0, -0.7),
             days=monthly_1y, strike=100.0, ql_xi=800.0, do_mc=True),
        dict(id="asian12-rho-neg95", model=Heston(100, 0.03, 0.01, 0.05, 1.5, 0.05, 0.7, -0.95),
             days=monthly_1y, strike=95.0, ql_xi=800.0, do_mc=True),
        dict(id="asian12-rho-neg99", model=Heston(100, 0.03, 0.01, 0.05, 1.5, 0.05, 0.7, -0.99),
             days=monthly_1y, strike=100.0, ql_xi=1500.0, do_mc=False),
        dict(id="asian20-5y-feller-viol", model=Heston(100, 0.03, 0.01, 0.04, 0.7, 0.05, 0.9, -0.8),
             days=quarterly_5y, strike=100.0, ql_xi=500.0, do_mc=False),
        dict(id="asian10-10y-long", model=Heston(100, 0.04, 0.01, 0.04, 1.0, 0.06, 0.6, -0.8),
             days=annual_10y, strike=100.0, ql_xi=300.0, do_mc=False),
        dict(id="asian20-20y-long", model=Heston(100, 0.04, 0.02, 0.04, 0.8, 0.05, 0.8, -0.85),
             days=annual_20y, strike=110.0, ql_xi=300.0, do_mc=False),
        dict(id="asian52-weekly", model=Heston(100, 0.03, 0.0, 0.04, 2.0, 0.04, 0.5, -0.7),
             days=weekly_1y, strike=100.0, ql_xi=500.0, do_mc=False),
        dict(id="asian-uneven-1d-1y", model=Heston(100, 0.03, 0.0, 0.04, 1.5, 0.04, 0.6, -0.75),
             days=[1, 365], strike=100.0, ql_xi=500.0, do_mc=False),
        dict(id="asian-neg-r-high-q", model=Heston(100, -0.02, 0.08, 0.06, 2.0, 0.06, 0.5, -0.6),
             days=monthly_1y, strike=90.0, ql_xi=400.0, do_mc=False),
        # --- Edge / failure probes ---
        dict(id="edge-short-1w-feller-viol", model=Heston(100, 0.03, 0.0, 0.04, 0.5, 0.04, 1.2, -0.8),
             days=[7], strike=100.0, ql_xi=2000.0, do_mc=False),
        dict(id="edge-v0-zero", model=Heston(100, 0.03, 0.0, 0.0, 1.5, 0.04, 0.5, -0.7),
             days=[365], strike=100.0, ql_xi=2000.0, do_mc=False),
        dict(id="edge-v0-zero-feller-viol", model=Heston(100, 0.03, 0.0, 0.0, 0.5, 0.02, 1.5, -0.9),
             days=[30], strike=100.0, ql_xi=2000.0, do_mc=False),
    ]


def probe_discriminant_zero():
    """Probe whether _riccati returns NaN when real z hits d == 0 (coalescing roots)."""
    # d^2 = (kappa - rho*xi*a)^2 - xi^2*(a^2 - a) = 0
    # Take kappa=1.0, xi=0.5, rho=0.0 => 1 - 0.25*(a^2 - a) = 0 => a^2 - a - 4 = 0 => a = (1 + sqrt(17))/2
    m = Heston(100.0, 0.03, 0.0, 0.04, 1.0, 0.04, 0.5, 0.0)
    a_crit = 0.5 * (1.0 + math.sqrt(17.0))
    val_code = log_geometric_transform(m, (1.0,), np.array([a_crit]))
    val_indep = indep_log_geom_cf(m, (1.0,), complex(a_crit))
    # Also test nearby a_crit + 1e-8
    val_near = log_geometric_transform(m, (1.0,), np.array([a_crit + 1e-8]))
    return dict(
        a_crit=a_crit,
        code_at_crit=str(val_code[0]),
        code_is_nan=bool(np.isnan(val_code[0])),
        indep_at_crit=float(val_indep.real),
        code_near_crit=float(val_near[0].real),
        abs_diff_near=abs(float(val_near[0].real) - float(val_indep.real)),
    )


def main():
    os.makedirs("results/verify-references-v1", exist_ok=True)
    grid = build_grid()
    rows = []

    print(f"{'case_id':28s} {'feller':>6s} {'price':>11s} {'|heston-QL|':>11s} {'|heston-Q|':>11s} {'|dDelta_QL|':>11s} {'CF_diff':>9s} {'evals':>7s} {'status'}")
    print("-" * 108)

    for case in grid:
        cid = case["id"]
        model = case["model"]
        days = case["days"]
        ft = tuple(d / 365.0 for d in days)
        strike = case["strike"]
        contract = SimpleNamespace(strike=strike, fixing_times=ft, maturity=ft[-1])

        rec = dict(
            id=cid,
            model=asdict(model),
            feller_ratio=model.feller_ratio,
            fixing_days=days,
            strike=strike,
        )

        # 1. mcpricing.heston
        try:
            res = heston_geometric_put(model, contract)
            rec["heston_price"] = res.price
            rec["heston_delta"] = res.delta
            rec["heston_refinement"] = res.refinement
            rec["heston_evals"] = res.evaluations
            rec["heston_error"] = None
        except Exception as exc:
            rec["heston_price"] = None
            rec["heston_delta"] = None
            rec["heston_refinement"] = None
            rec["heston_evals"] = None
            rec["heston_error"] = f"{type(exc).__name__}: {exc}"

        # 2. QuantLib
        try:
            ql_p, ql_d = ql_heston_put(model, days, strike, xi_limit=case["ql_xi"])
            rec["ql_price"] = ql_p
            rec["ql_delta"] = ql_d
            rec["ql_error"] = None
        except Exception as exc:
            rec["ql_price"] = None
            rec["ql_delta"] = None
            rec["ql_error"] = f"{type(exc).__name__}: {exc}"

        # 3. Independent quad
        try:
            q_p, q_d, err_p, err_d = indep_heston_put_quad(model, ft, strike)
            rec["quad_price"] = q_p
            rec["quad_delta"] = q_d
            rec["quad_err_p"] = err_p
            rec["quad_error"] = None
        except Exception as exc:
            rec["quad_price"] = None
            rec["quad_delta"] = None
            rec["quad_error"] = f"{type(exc).__name__}: {exc}"

        # 4. Branch-cut CF check
        try:
            cf_diff, cf_u, jump = check_branch_cut_continuity(model, ft)
            rec["cf_max_diff"] = cf_diff
            rec["cf_max_diff_u"] = cf_u
        except Exception as exc:
            rec["cf_max_diff"] = None
            rec["cf_error"] = f"{type(exc).__name__}: {exc}"

        # 5. Brute-force MC on selected cases
        if case["do_mc"]:
            mc_p, mc_se, total_steps = brute_force_heston_mc(model, ft, strike)
            rec["mc_price"] = mc_p
            rec["mc_se"] = mc_se
            rec["mc_steps"] = total_steps
            if rec["heston_price"] is not None:
                rec["mc_zscore"] = (mc_p - rec["heston_price"]) / mc_se if mc_se > 0 else None

        # Differences
        if rec["heston_price"] is not None and rec["ql_price"] is not None:
            rec["diff_ql_price"] = abs(rec["heston_price"] - rec["ql_price"])
            rec["diff_ql_delta"] = abs(rec["heston_delta"] - rec["ql_delta"])
        if rec["heston_price"] is not None and rec["quad_price"] is not None:
            rec["diff_quad_price"] = abs(rec["heston_price"] - rec["quad_price"])
            rec["diff_quad_delta"] = abs(rec["heston_delta"] - rec["quad_delta"])

        rows.append(rec)

        p_str = f"{rec['heston_price']:11.6f}" if rec["heston_price"] is not None else f"{'FAIL':>11s}"
        dql = f"{rec.get('diff_ql_price', float('nan')):11.3e}" if "diff_ql_price" in rec else f"{'n/a':>11s}"
        dq = f"{rec.get('diff_quad_price', float('nan')):11.3e}" if "diff_quad_price" in rec else f"{'n/a':>11s}"
        ddql = f"{rec.get('diff_ql_delta', float('nan')):11.3e}" if "diff_ql_delta" in rec else f"{'n/a':>11s}"
        cfd = f"{rec['cf_max_diff']:9.2e}" if rec.get("cf_max_diff") is not None else f"{'n/a':>9s}"
        ev = f"{rec['heston_evals']:7d}" if rec["heston_evals"] is not None else f"{'n/a':>7s}"
        st = rec["heston_error"] or "OK"
        if "mc_zscore" in rec and rec["mc_zscore"] is not None:
            st += f" | MC={rec['mc_price']:.4f}+/-{rec['mc_se']:.4f} (z={rec['mc_zscore']:+.2f})"
        print(f"{cid:28s} {model.feller_ratio:6.3f} {p_str} {dql} {dq} {ddql} {cfd} {ev} {st}")

    disc_probe = probe_discriminant_zero()
    print("\nDiscriminant d==0 probe:", disc_probe)

    out = dict(
        metadata=dict(
            stage="Stage 4: mcpricing/heston.py verification",
            command=" ".join(sys.argv),
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            quantlib=ql.__version__,
            mc_seed=20261225,
            source_hashes={
                "mcpricing/heston.py": _sha256("mcpricing/heston.py"),
                "benchmarks/verify_heston.py": _sha256("benchmarks/verify_heston.py"),
            },
        ),
        cases=rows,
        discriminant_zero_probe=disc_probe,
    )
    out_path = "results/verify-references-v1/stage4_heston.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
