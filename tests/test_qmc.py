import math
import unittest
import warnings
import numpy as np

from mcpricing.qmc import (
    MAX_SOBOL_DIM,
    norm_ppf,
    sobol_direction_numbers,
    sobol_points,
    sobol_uint32,
)

try:
    from scipy.stats import norm as scipy_norm
    from scipy.stats import qmc as scipy_qmc
except ImportError:  # pragma: no cover - optional reference dependency
    scipy_norm = None
    scipy_qmc = None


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


if __name__ == "__main__":
    unittest.main()
