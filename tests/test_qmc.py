from dataclasses import replace
import math
import unittest
import warnings
import numpy as np

from mcpricing.asian import fit_control, geometric_put
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM, path_summaries, summary_from_brownian
from mcpricing.qmc import (
    CONSTRUCTIONS,
    MAX_SOBOL_DIM,
    average_variance_shares,
    brownian_matrix,
    brownian_paths,
    fit_rqmc_control,
    fixed_control,
    norm_ppf,
    price_asian_rqmc,
    sobol_direction_numbers,
    sobol_points,
    sobol_uint32,
    student_t_critical,
)

try:
    from scipy.stats import norm as scipy_norm
    from scipy.stats import qmc as scipy_qmc
    from scipy.stats import t as scipy_t
except ImportError:  # pragma: no cover - optional reference dependency
    scipy_norm = None
    scipy_qmc = None
    scipy_t = None


class SobolPointTests(unittest.TestCase):
    def test_unscrambled_matches_scipy_across_dimensions(self):
        if scipy_qmc is None:
            self.skipTest("SciPy is not installed.")
        for dim, n in ((1, 64), (2, 128), (12, 256), (52, 512), (260, 256)):
            with self.subTest(dim=dim, n=n):
                got = sobol_points(n, dim, scramble=False)
                ref = scipy_qmc.Sobol(d=dim, scramble=False).random(n)
                np.testing.assert_array_equal(got, ref)
        # Non-power-of-two n and nonzero start index also match exactly.
        full = sobol_points(300, 15, scramble=False)
        sliced = sobol_points(117, 15, scramble=False, start=83)
        np.testing.assert_array_equal(sliced, full[83:200])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ref_full = scipy_qmc.Sobol(d=15, scramble=False).random(300)
        np.testing.assert_array_equal(full, ref_full)

    def test_scrambling_preserves_tms_net_stratification(self):
        m = 8
        n = 1 << m
        dim = 16
        unscrambled = sobol_points(n, dim, scramble=False)
        for seed in (11, 29, 103):
            u = sobol_points(n, dim, scramble=True, seed=seed)
            # Strictly inside (0, 1), never 0 or 1.
            self.assertTrue(np.all((u > 0.0) & (u < 1.0)))
            # 1D (0, m, 1)-net: every elementary interval [a/2^m, (a+1)/2^m) has count 1.
            bins_1d = np.floor(u * n).astype(np.int64)
            for j in range(dim):
                counts = np.bincount(bins_1d[:, j], minlength=n)
                self.assertTrue(np.all(counts == 1))
            # 2D (t, m, 2)-net checks:
            # Pair (0, 1) has t = 0: every 2^k1 x 2^k2 partition with k1 + k2 = m has count 1.
            for k1 in range(m + 1):
                k2 = m - k1
                b0 = np.floor(u[:, 0] * (1 << k1)).astype(np.int64)
                b1 = np.floor(u[:, 1] * (1 << k2)).astype(np.int64)
                flat = b0 * (1 << k2) + b1
                self.assertTrue(np.all(np.bincount(flat, minlength=n) == 1))
            # Pairs with small t: check exact net count 2^t for k1 + k2 = m - t.
            for (j1, j2, t) in ((0, 2, 1), (1, 2, 1), (2, 3, 1), (4, 11, 2)):
                for k1 in range(m - t + 1):
                    k2 = (m - t) - k1
                    n_bins = 1 << (m - t)
                    # Verify both unscrambled and scrambled satisfy exact 2^t count.
                    for arr in (unscrambled, u):
                        b1 = np.floor(arr[:, j1] * (1 << k1)).astype(np.int64)
                        b2 = np.floor(arr[:, j2] * (1 << k2)).astype(np.int64)
                        counts = np.bincount(b1 * (1 << k2) + b2, minlength=n_bins)
                        self.assertTrue(np.all(counts == (1 << t)),
                                        f"Pair {(j1, j2)} k=({k1},{k2}) failed t={t}")

    def test_marginal_uniformity_and_endpoints(self):
        rng = np.random.default_rng(2026)
        # Collect point 0 (all zeros unscrambled) across 4096 independent scrambles.
        samples = np.array([sobol_points(1, 4, scramble=True, seed=rng)[0] for _ in range(4096)])
        self.assertTrue(np.all((samples > 0.0) & (samples < 1.0)))
        # Mean ~ 0.5, variance ~ 1/12 for each coordinate.
        for j in range(4):
            self.assertAlmostEqual(float(samples[:, j].mean()), 0.5, delta=4 * math.sqrt(1 / (12 * 4096)))
            self.assertAlmostEqual(float(samples[:, j].var(ddof=1)), 1.0 / 12.0, delta=0.015)

    def test_unbiased_on_smooth_function(self):
        # f(u0, u1, u2) = exp(u0 + u1 - 0.5 * u2), known integral = (e - 1)^2 * 2 * (1 - e^-0.5)
        truth = ((math.e - 1.0) ** 2) * 2.0 * (1.0 - math.exp(-0.5))
        rng = np.random.default_rng(777)
        n_scrambles = 256
        n = 64
        estimates = np.empty(n_scrambles)
        for r in range(n_scrambles):
            u = sobol_points(n, 3, scramble=True, seed=rng)
            estimates[r] = float(np.exp(u[:, 0] + u[:, 1] - 0.5 * u[:, 2]).mean())
        mean = float(estimates.mean())
        se = float(estimates.std(ddof=1) / math.sqrt(n_scrambles))
        self.assertLess(abs(mean - truth), 4.0 * se)

    def test_variance_falls_faster_than_one_over_n(self):
        # Smooth 2D integrand f(u0, u1) = exp(u0 + u1), where Owen-scrambled Sobol'
        # achieves O(n^-3 (log n)) variance vs O(n^-1) for plain Monte Carlo.
        rng = np.random.default_rng(31415)
        ns = [1 << m for m in range(5, 12)]
        variances = []
        for n in ns:
            ests = []
            for _ in range(64):
                u = sobol_points(n, 2, scramble=True, seed=rng)
                ests.append(float(np.exp(u[:, 0] + u[:, 1]).mean()))
            variances.append(float(np.var(ests, ddof=1)))
        slope = float(np.polyfit(np.log(ns), np.log(variances), 1)[0])
        self.assertLess(slope, -2.0, f"Expected variance slope steeper than -2, got {slope:.3f}")

    def test_norm_ppf_matches_scipy(self):
        if scipy_norm is None:
            self.skipTest("SciPy is not installed.")
        p = np.concatenate([
            np.array([2.0**-53, 1e-15, 1e-12, 1e-9, 1e-6, 0.075, 0.5, 0.925,
                      1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-12, 1.0 - 1e-15, 1.0 - 2.0**-53]),
            np.linspace(1e-5, 1.0 - 1e-5, 2000),
        ])
        got = norm_ppf(p)
        ref = scipy_norm.ppf(p)
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)

    def test_invalid_inputs(self):
        for bad_d in (0, -1, MAX_SOBOL_DIM + 1, True, 2.5):
            with self.assertRaises(ValueError):
                sobol_direction_numbers(bad_d)
        for bad_n in (0, -5, True, 1.5):
            with self.assertRaises(ValueError):
                sobol_points(bad_n, 2, scramble=False)
        for bad_p in ([0.0], [1.0], [-0.1], [1.1], [float("nan")]):
            with self.assertRaises(ValueError):
                norm_ppf(bad_p)
        self.assertEqual(sobol_uint32(4, 3).dtype, np.uint32)


class PathConstructionTests(unittest.TestCase):
    def test_exact_covariance_for_all_constructions(self):
        schedules = [
            (1.0,),
            (0.1, 1.5),
            (7 / 365, 31 / 365, 80 / 365, 121 / 365, 220 / 365, 1.0),
            tuple(round(365 * i / 12) / 365 for i in range(1, 13)),
            tuple(round(730 * i / 52) / 365 for i in range(1, 53)),
        ]
        for times in schedules:
            expected = np.minimum.outer(times, times)
            for construction in CONSTRUCTIONS:
                with self.subTest(m=len(times), construction=construction):
                    A = brownian_matrix(times, construction=construction)
                    self.assertEqual(A.shape, (len(times), len(times)))
                    np.testing.assert_allclose(A @ A.T, expected, rtol=1e-13, atol=1e-13)

    def test_increments_matches_gbm_path_summaries(self):
        model = GBM(100.0, 0.03, 0.01, 0.3)
        times = (7 / 365, 31 / 365, 80 / 365, 121 / 365, 220 / 365, 1.0)
        u = sobol_points(128, len(times), scramble=True, seed=99)
        W = brownian_paths(u, times, construction="increments")
        z = norm_ppf(u)
        from_qmc = summary_from_brownian(model, times, W)
        from_gbm = path_summaries(model, times, z)
        for field in ("arithmetic", "geometric", "arithmetic_vega", "geometric_vega"):
            np.testing.assert_allclose(getattr(from_qmc, field), getattr(from_gbm, field),
                                       rtol=1e-13, atol=1e-12)

    def test_variance_shares_exact_and_matches_pick_freeze(self):
        model = GBM(100.0, 0.03, 0.0, 0.3)
        times = (7 / 365, 31 / 365, 80 / 365, 121 / 365, 220 / 365, 1.0)
        contract = AsianPut(105.0, times, times[-1])
        shares = {}
        for construction in CONSTRUCTIONS:
            res = average_variance_shares(model, contract, construction, max_coords=len(times))
            shares[construction] = res
            self.assertAlmostEqual(res["cumulative"][-1], 1.0, places=12)
            # Cumulative closed Sobol' indices are monotonically non-decreasing.
            for a, b in zip(res["cumulative"], res["cumulative"][1:]):
                self.assertLessEqual(a, b + 1e-12)
        # On a multi-fixing schedule, PCA concentrates the most variance in coordinate 1,
        # and Brownian bridge concentrates far more than increments.
        self.assertGreater(shares["pca"]["cumulative"][0], shares["bridge"]["cumulative"][0])
        self.assertGreater(shares["bridge"]["cumulative"][0], shares["increments"]["cumulative"][0])

        # Independent pick-freeze MC cross-check for cumulative 2-coordinate Sobol' index under bridge.
        rng = np.random.default_rng(12345)
        n = 50000
        A = brownian_matrix(times, "bridge")
        z1 = rng.standard_normal((n, len(times)))
        z2 = rng.standard_normal((n, len(times)))
        z_mix = z2.copy()
        z_mix[:, :2] = z1[:, :2]
        a1 = summary_from_brownian(model, times, z1 @ A.T).arithmetic
        a2 = summary_from_brownian(model, times, z_mix @ A.T).arithmetic
        # Cov(A(z1), A(z_mix)) = Var(E[A | Z_1, Z_2])
        mc_total = float(np.var(a1, ddof=1))
        mc_cov = float(np.cov(a1, a2, ddof=1)[0, 1])
        self.assertAlmostEqual(mc_total, shares["bridge"]["total_variance"],
                               delta=0.03 * shares["bridge"]["total_variance"])
        self.assertAlmostEqual(mc_cov / mc_total, shares["bridge"]["cumulative"][1], delta=0.015)

    def test_invalid_construction_rejected(self):
        with self.assertRaises(ValueError):
            brownian_matrix((0.5, 1.0), construction="cholesky")
        with self.assertRaises(ValueError):
            brownian_paths(np.full((4, 3), 0.5), (0.5, 1.0), construction="increments")


class RQMCEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.model = GBM(100.0, 0.03, 0.0, 0.2)
        self.contract = AsianPut(100.0, tuple(round(365 * i / 12) / 365 for i in range(1, 13)), 1.0)
        self.ref = asian_put_reference(self.model, self.contract).price

    def test_student_t_critical_matches_scipy(self):
        if scipy_t is None:
            self.skipTest("SciPy is not installed.")
        for df in (1, 2, 3, 7, 15, 31, 100, 3000):
            for conf in (0.90, 0.95, 0.99):
                got = student_t_critical(df, conf)
                ref = float(scipy_t.ppf(0.5 * (1.0 + conf), df))
                self.assertAlmostEqual(got, ref, delta=1e-11)

    def test_price_accuracy_and_interval_formula(self):
        mc_ctrl = fit_control(self.model, self.contract, pilot_paths=4096, seed=101)
        unit_ctrl = fixed_control(self.model, self.contract, 1.0)
        rqmc_ctrl = fit_rqmc_control(
            self.model, self.contract, n_points=256, n_randomisations=32,
            seed=102, construction="pca",
        )
        for construction in CONSTRUCTIONS:
            for ctrl in (None, mc_ctrl, unit_ctrl, rqmc_ctrl):
                est = price_asian_rqmc(
                    self.model, self.contract, n_points=256, n_randomisations=16,
                    seed=201, construction=construction, control=ctrl,
                )
                self.assertEqual(est.independent_samples, 16)
                self.assertEqual(est.degrees_of_freedom, 15)
                self.assertEqual(est.path_evaluations, 16 * 256)
                self.assertEqual(est.fixing_evaluations, 16 * 256 * 12)
                self.assertEqual(len(est.randomisation_estimates), 16)
                arr = np.asarray(est.randomisation_estimates)
                self.assertAlmostEqual(est.price, float(arr.mean()), places=14)
                expected_se = float(arr.std(ddof=1) / math.sqrt(16))
                self.assertAlmostEqual(est.standard_error, expected_se, places=14)
                hw = student_t_critical(15, 0.95) * expected_se
                self.assertAlmostEqual(est.interval[0], est.price - hw, places=14)
                self.assertAlmostEqual(est.interval[1], est.price + hw, places=14)
                self.assertLess(abs(est.price - self.ref), 5.0 * est.standard_error + 1e-12)

    def test_block_size_invariance(self):
        ctrl = fixed_control(self.model, self.contract, 1.0)
        a = price_asian_rqmc(self.model, self.contract, 128, 8, 55, "bridge", control=ctrl, block_size=8)
        b = price_asian_rqmc(self.model, self.contract, 128, 8, 55, "bridge", control=ctrl, block_size=32)
        c = price_asian_rqmc(self.model, self.contract, 128, 8, 55, "bridge", control=ctrl, block_size=4096)
        for other in (b, c):
            self.assertAlmostEqual(a.price, other.price, places=13)
            self.assertAlmostEqual(a.standard_error, other.standard_error, places=13)
            np.testing.assert_allclose(a.randomisation_estimates, other.randomisation_estimates, rtol=1e-13, atol=1e-13)

    def test_one_fixing_control_identity(self):
        c1 = AsianPut(100.0, (1.0,), 1.0)
        ctrl = fixed_control(self.model, c1, 1.0)
        est = price_asian_rqmc(self.model, c1, 64, 8, 77, "pca", control=ctrl)
        self.assertAlmostEqual(est.price, geometric_put(self.model, c1), places=13)
        self.assertLess(est.standard_error, 1e-13)

    def test_provenance_and_input_validation(self):
        ctrl = fit_control(self.model, self.contract, pilot_paths=100, seed=42)
        with self.assertRaises(ValueError):
            price_asian_rqmc(self.model, self.contract, 32, 8, 42, "pca", control=ctrl)
        with self.assertRaises(ValueError):
            price_asian_rqmc(replace(self.model, rate=0.05), self.contract, 32, 8, 43, "pca", control=ctrl)
        with self.assertRaises(ValueError):
            price_asian_rqmc(self.model, self.contract, 32, 1, 43, "pca")
        with self.assertRaises(ValueError):
            price_asian_rqmc(self.model, self.contract, 32, 8, 43, "pca", confidence=1.0)
        with self.assertRaises(ValueError):
            price_asian_rqmc(self.model, self.contract, 32, 8, 43, "pca", control=1.0)
        with self.assertRaises(ValueError):
            price_asian_rqmc(self.model, self.contract, 32, 8, 43, "pca", block_size=7)


if __name__ == "__main__":
    unittest.main()
