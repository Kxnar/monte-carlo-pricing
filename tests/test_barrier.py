"""Tests for the discretely monitored down-and-out put reference and estimators."""
import math
import unittest
import numpy as np

from mcpricing.barrier import (
    DownAndOutPut,
    _erfc_vec,
    _inv_mills_and_log_sf,
    _oss_propagate,
    barrier_put_reference,
    continuous_down_and_out_put,
    estimate_central_fd,
    estimate_likelihood_ratio,
    estimate_naive_pathwise,
    estimate_one_step_survival,
    estimate_oss_conditional,
    naive_pathwise_bias_reference,
    tune_central_fd,
)
from mcpricing.gbm import GBM

try:
    from scipy.special import erfc as sp_erfc, erfcx as sp_erfcx
    from scipy.stats import multivariate_normal, norm as sp_norm
except ImportError:
    sp_erfc = None
    sp_erfcx = None
    multivariate_normal = None
    sp_norm = None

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
        times = (0.1, 0.25, 0.6, 1.0)  # non-uniform monitoring dates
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
            self.assertLess(err_b, 0.25 * err_u)

        ratio_u = math.log(errors_unshifted[0] / errors_unshifted[2]) / math.log(counts[2] / counts[0])
        ratio_b = math.log(errors_bgk[0] / errors_bgk[2]) / math.log(counts[2] / counts[0])
        self.assertGreater(ratio_u, 0.45)
        self.assertLess(ratio_u, 0.60)
        self.assertGreater(ratio_b, 0.95)

    def test_special_functions_accuracy(self):
        if sp_erfc is None or sp_norm is None:
            self.skipTest("scipy is required to verify special function approximations")
        xs = np.concatenate([np.linspace(-25.0, 25.0, 2001), np.array([0.0, 0.46875, 4.0])])
        ref_erfc = sp_erfc(xs)
        got_erfc = _erfc_vec(xs)
        mask = ref_erfc > 1e-300
        self.assertLess(float(np.max(np.abs(got_erfc[mask] - ref_erfc[mask]) / ref_erfc[mask])), 1e-14)

        a = np.concatenate([np.linspace(-8.5, 7.0, 500), np.linspace(7.01, 30.0, 500)])
        lam, lsf, _ = _inv_mills_and_log_sf(a)
        ref_lsf = sp_norm.logsf(a)
        ref_lam = math.sqrt(2.0 / math.pi) / sp_erfcx(a / math.sqrt(2.0))
        self.assertLess(float(np.max(np.abs(lam - ref_lam) / ref_lam)), 1e-13)
        self.assertLess(float(np.max(np.abs(lsf - ref_lsf))), 1e-12)

    def test_conditional_step_is_an_exact_truncated_normal(self):
        if sp_norm is None:
            self.skipTest("scipy is required to invert the truncated normal independently")
        for a, dividend in ((-6.0, 0.0), (-1.0, 0.0), (0.0, 0.5), (3.0, 1.0), (12.0, 3.0)):
            model = GBM(spot=100.0, rate=0.0, dividend=dividend, volatility=0.25)
            mu = -dividend - 0.5 * 0.25 ** 2  # one step of length 1 whose barrier lies at Z = a
            log_barrier = math.log(100.0) + mu + 0.25 * a
            with self.subTest(a=a):
                contract = DownAndOutPut(200.0, math.exp(log_barrier), (1.0,), 1.0)
                x, _, _, weight, _, _ = _oss_propagate(model, contract, 1, 20000, np.random.default_rng(5))
                u = np.random.default_rng(5).random(20000)
                z = (x - math.log(100.0) - mu) / 0.25
                np.testing.assert_allclose(z, sp_norm.isf(u * sp_norm.sf(a)), rtol=0.0, atol=1e-11)
                np.testing.assert_allclose(weight, sp_norm.sf(a), rtol=1e-12)

    def test_impossible_survival_gives_zero(self):
        # The drift needs a 100 standard deviation move to survive: Phi(-100) underflows to 0.
        model = GBM(spot=100.0, rate=0.0, dividend=2.0, volatility=0.02)
        contract = DownAndOutPut(110.0, 99.0, (0.5, 1.0), 1.0)
        for fn in (estimate_one_step_survival, estimate_oss_conditional):
            est = fn(model, contract, n_paths=64, seed=3)
            self.assertEqual((est.price, est.delta, est.vega), (0.0, 0.0, 0.0))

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


class BarrierGreekEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)

    def test_naive_pathwise_bias_matches_formula(self):
        cases = [
            (70.0, 100.0, (0.25, 0.5, 0.75, 1.0)),
            (90.0, 110.0, tuple((i + 1) / 12 for i in range(11)) + (1.0,)),
            (88.0, 105.0, (0.2, 0.55, 1.0)),  # non-uniform dates
            (88.0, 105.0, (0.1, 0.2, 0.55, 1.0)),  # unequal steps between the first and last date
        ]
        for idx, (barrier, strike, times) in enumerate(cases):
            contract = DownAndOutPut(strike=strike, barrier=barrier, monitoring_times=times, maturity=1.0)
            bref = naive_pathwise_bias_reference(self.model, contract)
            self.assertLess(bref.refinement, 1e-9)

            # Independent check: missing_delta == -(B / S_0) * dV/dB.
            hb = 1e-4
            v_up = barrier_put_reference(
                self.model, DownAndOutPut(strike, barrier + hb, times, 1.0)
            ).price
            v_dn = barrier_put_reference(
                self.model, DownAndOutPut(strike, barrier - hb, times, 1.0)
            ).price
            fd_missing = -(barrier / self.model.spot) * (v_up - v_dn) / (2.0 * hb)
            self.assertAlmostEqual(bref.missing_delta, fd_missing, delta=1e-7)

            est = estimate_naive_pathwise(self.model, contract, n_paths=65536, seed=1000 + idx)
            with self.subTest(barrier=barrier, strike=strike, m=len(times)):
                # Naive pathwise fails badly against the true Greeks.
                self.assertGreater(abs(est.delta - bref.true_delta) / est.delta_se, 20.0)
                self.assertGreater(abs(est.vega - bref.true_vega) / est.vega_se, 20.0)
                # Measured naive pathwise equals true Greek minus the exact missing term.
                self.assertLess(abs(est.delta - bref.expected_naive_delta) / est.delta_se, 4.0)
                self.assertLess(abs(est.vega - bref.expected_naive_vega) / est.vega_se, 4.0)

    def test_unbiased_estimators_match_reference(self):
        cases = [
            (70.0, 100.0, tuple((i + 1) / 4 for i in range(3)) + (1.0,)),
            (90.0, 110.0, tuple((i + 1) / 12 for i in range(11)) + (1.0,)),
            (95.0, 110.0, tuple((i + 1) / 12 for i in range(11)) + (1.0,)),
            (88.0, 105.0, (0.15, 0.45, 1.0)),
            (88.0, 105.0, (0.1, 0.2, 0.55, 1.0)),
        ]
        for idx, (barrier, strike, times) in enumerate(cases):
            contract = DownAndOutPut(strike=strike, barrier=barrier, monitoring_times=times, maturity=1.0)
            ref = barrier_put_reference(self.model, contract)
            for j, fn in enumerate(
                (estimate_likelihood_ratio, estimate_one_step_survival, estimate_oss_conditional)
            ):
                est = fn(self.model, contract, n_paths=32768, seed=2000 + 10 * idx + j)
                with self.subTest(method=est.method, barrier=barrier, m=len(times)):
                    self.assertLess(abs(est.price - ref.price) / est.price_se, 4.0)
                    self.assertLess(abs(est.delta - ref.delta) / est.delta_se, 4.0)
                    self.assertLess(abs(est.vega - ref.vega) / est.vega_se, 4.0)

    def test_survival_greeks_are_derivatives_of_the_price_on_fixed_uniforms(self):
        # The estimators are differentiable in spot and volatility for fixed uniforms, so their
        # Greeks must equal the difference quotient of their own price, term for term.
        contract = DownAndOutPut(110.0, 90.0, (0.1, 0.25, 0.6, 1.0), 1.0)
        for fn in (estimate_one_step_survival, estimate_oss_conditional):
            price = lambda spot, vol: fn(GBM(spot, 0.03, 0.01, vol), contract, n_paths=4096, seed=9).price
            est = fn(self.model, contract, n_paths=4096, seed=9)
            with self.subTest(method=est.method):
                delta = (price(100.0 + 1e-3, 0.25) - price(100.0 - 1e-3, 0.25)) / 2e-3
                vega = (price(100.0, 0.25 + 1e-5) - price(100.0, 0.25 - 1e-5)) / 2e-5
                self.assertAlmostEqual(est.delta, delta, delta=1e-5)
                self.assertAlmostEqual(est.vega, vega, delta=1e-3)

    def test_central_fd_estimates_the_difference_quotient(self):
        # Its expectation is the central difference of the exact price, not the derivative.
        contract = DownAndOutPut(110.0, 90.0, (0.25, 0.5, 0.75, 1.0), 1.0)
        exact = lambda spot, vol: barrier_put_reference(GBM(spot, 0.03, 0.01, vol), contract).price
        est = estimate_central_fd(self.model, contract, n_paths=65536, seed=17, bump_spot=5.0, bump_vol=0.05)
        delta = (exact(105.0, 0.25) - exact(95.0, 0.25)) / 10.0
        vega = (exact(100.0, 0.30) - exact(100.0, 0.20)) / 0.10
        self.assertLess(abs(est.price - exact(100.0, 0.25)), 4.0 * est.price_se)
        self.assertLess(abs(est.delta - delta), 4.0 * est.delta_se)
        self.assertLess(abs(est.vega - vega), 4.0 * est.vega_se)
        self.assertGreater(abs(vega), 20.0 * est.vega_se)  # so a factor of two cannot pass

    def test_block_size_does_not_matter_and_costs_are_counted(self):
        contract = DownAndOutPut(110.0, 90.0, (0.25, 0.5, 0.75, 1.0), 1.0)
        for fn, bumps, paths, steps in ((estimate_likelihood_ratio, {}, 1, 1),
                                        (estimate_central_fd, dict(bump_spot=2.0, bump_vol=0.02), 5, 3)):
            whole, blocks = (fn(self.model, contract, n_paths=1000, seed=6, block_size=b, **bumps) for b in (1000, 300))
            for name in ("price", "price_se", "delta", "delta_se", "vega", "vega_se"):
                self.assertAlmostEqual(getattr(whole, name), getattr(blocks, name), delta=1e-12)
            # Central differences: 5 payoffs per observation, but only 3 simulated paths of 4 steps.
            self.assertEqual((whole.path_evaluations, whole.step_evaluations), (paths * 1000, steps * 4000))

    def test_oss_conditional_exact_at_m1_and_reduces_variance(self):
        c1 = DownAndOutPut(strike=110.0, barrier=85.0, monitoring_times=(1.0,), maturity=1.0)
        ref1 = barrier_put_reference(self.model, c1)
        rb1 = estimate_oss_conditional(self.model, c1, n_paths=128, seed=1)
        self.assertAlmostEqual(rb1.price, ref1.price, delta=1e-13)
        self.assertAlmostEqual(rb1.delta, ref1.delta, delta=1e-13)
        self.assertAlmostEqual(rb1.vega, ref1.vega, delta=1e-13)
        self.assertEqual(rb1.delta_se, 0.0)

        c4 = DownAndOutPut(strike=110.0, barrier=90.0, monitoring_times=(0.25, 0.5, 0.75, 1.0), maturity=1.0)
        oss = estimate_one_step_survival(self.model, c4, n_paths=32768, seed=71)
        rb = estimate_oss_conditional(self.model, c4, n_paths=32768, seed=72)
        self.assertLess(rb.delta_se, oss.delta_se)
        self.assertLess(rb.vega_se, oss.vega_se)

    def test_lr_variance_grows_with_monitoring_dates(self):
        c4 = DownAndOutPut(strike=110.0, barrier=80.0, monitoring_times=(0.25, 0.5, 0.75, 1.0), maturity=1.0)
        c52 = DownAndOutPut(
            strike=110.0,
            barrier=80.0,
            monitoring_times=tuple((i + 1) / 52 for i in range(51)) + (1.0,),
            maturity=1.0,
        )
        lr4 = estimate_likelihood_ratio(self.model, c4, n_paths=32768, seed=301)
        lr52 = estimate_likelihood_ratio(self.model, c52, n_paths=32768, seed=302)
        # Delta score variance scales like 1/dt_1 = m; vega score variance scales like m.
        self.assertGreater(lr52.delta_se, 2.0 * lr4.delta_se)
        self.assertGreater(lr52.vega_se, 2.0 * lr4.vega_se)

    def test_central_fd_u_curve_and_pilot(self):
        times = tuple((i + 1) / 12 for i in range(11)) + (1.0,)
        contract = DownAndOutPut(strike=110.0, barrier=80.0, monitoring_times=times, maturity=1.0)
        ref = barrier_put_reference(self.model, contract)

        # Evaluate RMSE at tiny, intermediate, and large spot bumps over 12 repeats.
        rmses = {}
        h_times_var = []
        for h in (0.05, 4.0, 16.0):
            errs = []
            vars_h = []
            for r in range(12):
                est = estimate_central_fd(
                    self.model, contract, n_paths=16384, seed=4000 + r, bump_spot=h, bump_vol=0.02
                )
                errs.append(est.delta - ref.delta)
                vars_h.append((est.delta_se ** 2) * 16384)
            rmses[h] = math.sqrt(sum(e * e for e in errs) / len(errs))
            if h <= 4.0:
                h_times_var.append(h * (sum(vars_h) / len(vars_h)))
        # Intermediate bump beats both tiny (variance dominated) and huge (bias dominated).
        self.assertLess(rmses[4.0], 0.5 * rmses[0.05])
        self.assertLess(rmses[4.0], 0.5 * rmses[16.0])
        # h * Var(D_FD(h)) stays of the same order across 80x change in h (Var ~ 1/h).
        self.assertLess(max(h_times_var) / min(h_times_var), 2.5)

        pilot = tune_central_fd(self.model, contract, target_paths=32768, pilot_paths=8192, seed=5001)
        self.assertGreater(pilot.bump_spot, 0.0)
        self.assertLess(pilot.bump_spot, self.model.spot - contract.barrier)
        self.assertGreater(pilot.bump_vol, 0.0)
        self.assertLess(pilot.bump_vol, self.model.volatility)
        est_fd = estimate_central_fd(
            self.model,
            contract,
            n_paths=32768,
            seed=5002,
            bump_spot=pilot.bump_spot,
            bump_vol=pilot.bump_vol,
        )
        self.assertLess(abs(est_fd.delta - ref.delta), 0.02)

        with self.assertRaises(ValueError):
            estimate_central_fd(self.model, contract, n_paths=1024, seed=1, bump_spot=25.0, bump_vol=0.01)


if __name__ == "__main__":
    unittest.main()
