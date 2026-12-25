"""Tests for the discretely monitored down-and-out put reference and estimators."""
import math
import unittest
import numpy as np

from mcpricing.barrier import (
    DownAndOutPut,
    barrier_put_reference,
    continuous_down_and_out_put,
)
from mcpricing.gbm import GBM

try:
    from scipy.stats import multivariate_normal
except ImportError:
    multivariate_normal = None

try:
    import QuantLib as ql
except ImportError:
    ql = None


def _norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _bs_put_and_greeks(spot, strike, rate, dividend, vol, maturity):
    """Independent Black-Scholes European put price, delta, gamma and vega."""
    sd = vol * math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate - dividend) * maturity) / sd + 0.5 * sd
    d2 = d1 - sd
    disc_r = math.exp(-rate * maturity)
    disc_q = math.exp(-dividend * maturity)
    price = strike * disc_r * _norm_cdf(-d2) - spot * disc_q * _norm_cdf(-d1)
    delta = -disc_q * _norm_cdf(-d1)
    gamma = disc_q * _norm_pdf(d1) / (spot * sd)
    vega = spot * disc_q * _norm_pdf(d1) * math.sqrt(maturity)
    return price, delta, gamma, vega


def _one_date_independent(model, strike, barrier, maturity):
    """m = 1 down-and-out put via Put(K) - Put(B) - (K - B) * DigitalPut(B)."""
    p_k, d_k, g_k, v_k = _bs_put_and_greeks(
        model.spot, strike, model.rate, model.dividend, model.volatility, maturity
    )
    p_b, d_b, g_b, v_b = _bs_put_and_greeks(
        model.spot, barrier, model.rate, model.dividend, model.volatility, maturity
    )
    sd = model.volatility * math.sqrt(maturity)
    d1_b = (
        math.log(model.spot / barrier) + (model.rate - model.dividend) * maturity
    ) / sd + 0.5 * sd
    d2_b = d1_b - sd
    disc_r = math.exp(-model.rate * maturity)
    dig_price = disc_r * _norm_cdf(-d2_b)
    dig_delta = -disc_r * _norm_pdf(d2_b) / (model.spot * sd)
    dig_gamma = disc_r * _norm_pdf(d2_b) * (d2_b / sd + 1.0) / (model.spot * model.spot * sd)
    # d(-d2_b)/dsigma = d1_b / sigma
    dig_vega = disc_r * _norm_pdf(d2_b) * (d1_b / model.volatility)
    jump = strike - barrier
    return (
        p_k - p_b - jump * dig_price,
        d_k - d_b - jump * dig_delta,
        g_k - g_b - jump * dig_gamma,
        v_k - v_b - jump * dig_vega,
    )


class BarrierReferenceTests(unittest.TestCase):
    def test_m1_matches_closed_form_decomposition(self):
        model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
        contract = DownAndOutPut(strike=110.0, barrier=85.0, monitoring_times=(1.0,), maturity=1.0)
        ref = barrier_put_reference(model, contract)
        price, delta, gamma, vega = _one_date_independent(model, 110.0, 85.0, 1.0)
        self.assertAlmostEqual(ref.price, price, delta=1e-13)
        self.assertAlmostEqual(ref.delta, delta, delta=1e-13)
        self.assertAlmostEqual(ref.gamma, gamma, delta=1e-13)
        self.assertAlmostEqual(ref.vega, vega, delta=1e-13)
        self.assertEqual(ref.refinement, 0.0)

    def test_m2_matches_bivariate_normal_formula(self):
        if multivariate_normal is None:
            self.skipTest("scipy is required for the bivariate normal check")
        model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
        t1, t2 = 0.35, 1.0
        strike, barrier = 105.0, 88.0
        contract = DownAndOutPut(strike=strike, barrier=barrier, monitoring_times=(t1, t2), maturity=t2)
        ref = barrier_put_reference(model, contract)

        sig, r, q, s0 = model.volatility, model.rate, model.dividend, model.spot
        mu1 = (r - q - 0.5 * sig * sig) * t1
        mu2 = (r - q - 0.5 * sig * sig) * t2
        s1, s2 = sig * math.sqrt(t1), sig * math.sqrt(t2)
        rho = math.sqrt(t1 / t2)
        a1 = (math.log(barrier / s0) - mu1) / s1
        a2 = (math.log(barrier / s0) - mu2) / s2
        c2 = (math.log(strike / s0) - mu2) / s2
        cov = [[1.0, -rho], [-rho, 1.0]]
        bvn = lambda u, v: float(multivariate_normal.cdf([u, v], mean=[0.0, 0.0], cov=cov))
        expected = (
            math.exp(-r * t2) * strike * (bvn(-a1, c2) - bvn(-a1, a2))
            - s0 * math.exp(-q * t2) * (bvn(-a1 + s1, c2 - s2) - bvn(-a1 + s1, a2 - s2))
        )
        self.assertAlmostEqual(ref.price, expected, delta=1e-12)
        self.assertLess(ref.refinement, 1e-12)

    def test_no_barrier_limit_matches_black_scholes(self):
        model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
        times = tuple((i + 1) / 12 for i in range(11)) + (1.0,)
        contract = DownAndOutPut(strike=110.0, barrier=1.0, monitoring_times=times, maturity=1.0)
        ref = barrier_put_reference(model, contract)
        price, delta, gamma, vega = _bs_put_and_greeks(100.0, 110.0, 0.03, 0.01, 0.25, 1.0)
        self.assertAlmostEqual(ref.price, price, delta=1e-12)
        self.assertAlmostEqual(ref.delta, delta, delta=1e-12)
        self.assertAlmostEqual(ref.gamma, gamma, delta=1e-12)
        self.assertAlmostEqual(ref.vega, vega, delta=1e-12)
        self.assertAlmostEqual(ref.survival_probability, 1.0, delta=1e-12)

    def test_greeks_match_finite_differences_and_homogeneity(self):
        model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
        times = (0.1, 0.25, 0.6, 1.0)  # also exercises non-uniform monitoring dates
        contract = DownAndOutPut(strike=110.0, barrier=90.0, monitoring_times=times, maturity=1.0)
        ref = barrier_put_reference(model, contract)

        h_s = 1e-3
        p_up = barrier_put_reference(GBM(100.0 + h_s, 0.03, 0.01, 0.25), contract).price
        p_dn = barrier_put_reference(GBM(100.0 - h_s, 0.03, 0.01, 0.25), contract).price
        self.assertAlmostEqual(ref.delta, (p_up - p_dn) / (2.0 * h_s), delta=1e-8)
        self.assertAlmostEqual(ref.gamma, (p_up - 2.0 * ref.price + p_dn) / (h_s * h_s), delta=1e-6)

        h_v = 1e-4
        pv_up = barrier_put_reference(GBM(100.0, 0.03, 0.01, 0.25 + h_v), contract).price
        pv_dn = barrier_put_reference(GBM(100.0, 0.03, 0.01, 0.25 - h_v), contract).price
        self.assertAlmostEqual(ref.vega, (pv_up - pv_dn) / (2.0 * h_v), delta=1e-5)

        # Price is homogeneous of degree 1 in (S_0, K, B).
        lam = 1.07
        scaled_ref = barrier_put_reference(
            GBM(lam * model.spot, model.rate, model.dividend, model.volatility),
            DownAndOutPut(lam * contract.strike, lam * contract.barrier, times, 1.0),
        )
        self.assertAlmostEqual(scaled_ref.price, lam * ref.price, delta=1e-12)

    def test_quantlib_continuous_and_discrete_mc(self):
        if ql is None:
            self.skipTest("QuantLib is required for the QuantLib cross-check")
        model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
        today = ql.Date(15, 1, 2026)
        ql.Settings.instance().evaluationDate = today
        dc = ql.Actual365Fixed()
        mat = today + 365
        proc = ql.BlackScholesMertonProcess(
            ql.QuoteHandle(ql.SimpleQuote(model.spot)),
            ql.YieldTermStructureHandle(ql.FlatForward(today, model.dividend, dc)),
            ql.YieldTermStructureHandle(ql.FlatForward(today, model.rate, dc)),
            ql.BlackVolTermStructureHandle(
                ql.BlackConstantVol(today, ql.NullCalendar(), model.volatility, dc)
            ),
        )
        # Continuous analytic cross-check.
        opt_cont = ql.BarrierOption(
            ql.Barrier.DownOut,
            90.0,
            0.0,
            ql.PlainVanillaPayoff(ql.Option.Put, 110.0),
            ql.EuropeanExercise(mat),
        )
        opt_cont.setPricingEngine(ql.AnalyticBarrierEngine(proc))
        cont_ours = continuous_down_and_out_put(
            model, DownAndOutPut(110.0, 90.0, (1.0,), 1.0), bgk_shift=False
        )
        self.assertAlmostEqual(cont_ours, opt_cont.NPV(), delta=1e-12)

        # QuantLib discrete-monitoring MC (isBiased=True checks barrier only at timeSteps dates).
        times = tuple((i + 1) / 12 for i in range(11)) + (1.0,)
        ref = barrier_put_reference(model, DownAndOutPut(110.0, 90.0, times, 1.0))
        opt_mc = ql.BarrierOption(
            ql.Barrier.DownOut,
            90.0,
            0.0,
            ql.PlainVanillaPayoff(ql.Option.Put, 110.0),
            ql.EuropeanExercise(mat),
        )
        opt_mc.setPricingEngine(
            ql.MCPRBarrierEngine(
                proc,
                timeSteps=12,
                brownianBridge=False,
                antitheticVariate=True,
                requiredSamples=100000,
                isBiased=True,
                seed=2026,
            )
        )
        se = opt_mc.errorEstimate()
        self.assertLess(abs(opt_mc.NPV() - ref.price), 4.0 * se)

    def test_bgk_continuous_approximation_rate(self):
        model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
        errors_unshifted = []
        errors_bgk = []
        counts = (12, 52, 252)
        for m in counts:
            times = tuple((i + 1) / m for i in range(m - 1)) + (1.0,)
            contract = DownAndOutPut(strike=110.0, barrier=90.0, monitoring_times=times, maturity=1.0)
            ref = barrier_put_reference(model, contract)
            self.assertLess(ref.refinement, 1e-9)
            err_u = abs(ref.price - continuous_down_and_out_put(model, contract, bgk_shift=False))
            err_b = abs(ref.price - continuous_down_and_out_put(model, contract, bgk_shift=True))
            errors_unshifted.append(err_u)
            errors_bgk.append(err_b)
            # BGK shift should substantially beat the unshifted continuous formula.
            self.assertLess(err_b, 0.25 * err_u)

        # Unshifted error decays like m^{-1/2}, BGK error decays like m^{-1}.
        ratio_u = math.log(errors_unshifted[0] / errors_unshifted[2]) / math.log(counts[2] / counts[0])
        ratio_b = math.log(errors_bgk[0] / errors_bgk[2]) / math.log(counts[2] / counts[0])
        self.assertGreater(ratio_u, 0.45)
        self.assertLess(ratio_u, 0.60)
        self.assertGreater(ratio_b, 0.95)

    def test_validation(self):
        with self.assertRaises(ValueError):
            DownAndOutPut(strike=100.0, barrier=100.0, monitoring_times=(1.0,), maturity=1.0)
        with self.assertRaises(ValueError):
            DownAndOutPut(strike=100.0, barrier=105.0, monitoring_times=(1.0,), maturity=1.0)
        with self.assertRaises(ValueError):
            barrier_put_reference(
                GBM(spot=90.0), DownAndOutPut(strike=100.0, barrier=90.0, monitoring_times=(1.0,), maturity=1.0)
            )
        with self.assertRaises(ValueError):
            barrier_put_reference(
                GBM(spot=100.0),
                DownAndOutPut(strike=100.0, barrier=85.0, monitoring_times=(0.5, 1.0), maturity=1.0),
                points_per_sd=0.5,
            )


if __name__ == "__main__":
    unittest.main()
