"""Tests for the optional compiled C++17 Asian put kernel."""
from dataclasses import replace
from decimal import Decimal, localcontext
from itertools import accumulate
import math
import statistics
import unittest
from unittest import mock

import numpy as np

from mcpricing import native
from mcpricing.asian import ControlFit, fit_control as py_fit_control, geometric_put, price_asian as py_price_asian
from mcpricing.conditioning import (
    NODES,
    WEIGHTS,
    heston_known_part as cond_heston_known,
    price_heston_asian,
    smoothed_remainder as cond_smoothed_remainder,
)
from mcpricing.gbm import AsianPut, GBM, path_summaries
from mcpricing.heston import Heston
from mcpricing.heston_paths import return_moments
from mcpricing.smooth_qmc import heston_remainder, price_asian_smooth_rqmc
from mcpricing.split_greeks import (
    _heston_known as split_heston_known,
    price_with_greeks,
    remainder_derivatives as split_remainder_derivatives,
    scale_moments,
)

numpy_remainder = lambda *a, **kw: cond_smoothed_remainder(*a, backend="numpy", **kw)
numpy_heston_known = lambda *a, **kw: cond_heston_known(*a, backend="numpy", **kw)
numpy_heston_known_greeks = lambda *a, **kw: split_heston_known(*a, backend="numpy", **kw)
numpy_remainder_derivatives = lambda *a, **kw: split_remainder_derivatives(*a, backend="numpy", **kw)


def backends():
    info = native.backend_info()
    return ("scalar", "avx2") if info["avx2_compiled"] and info["cpu_avx2_fma"] else ("scalar",)


def parameters(model, contract):
    return (model.spot, model.rate, model.dividend, model.volatility,
            contract.strike, contract.maturity, contract.fixing_times)


def raw_price(model, contract, n_paths, seed, **options):
    return native._ext.price_asian(*parameters(model, contract), n_paths, seed, **options)


class NativeUnavailableTests(unittest.TestCase):
    """Verify explicit failure behavior when the optional extension is absent."""

    def test_missing_extension_never_falls_back_silently(self):
        model = GBM()
        contract = AsianPut(100.0, (0.5, 1.0), 1.0)
        with mock.patch.object(native, "_ext", None):
            self.assertFalse(native.available())
            with self.assertRaises(RuntimeError):
                native.price_asian(model, contract, n_paths=100, seed=1)
            with self.assertRaises(RuntimeError):
                native.fit_control(model, contract, pilot_paths=100, seed=1)
            with self.assertRaises(RuntimeError):
                native.payoffs_from_shocks(model, contract, np.zeros((2, 2)))
            with self.assertRaises(RuntimeError):
                native.backend_info()


@unittest.skipUnless(native.available(), "optional native extension mcpricing._native is not built")
class NativeKernelTests(unittest.TestCase):
    def setUp(self):
        self.model = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.2)
        self.monthly = AsianPut(100.0, tuple((i + 1) / 12.0 for i in range(12)), 1.0)

    def test_philox4x32_10_known_answer_vectors(self):
        # Official Random123 known-answer test vectors for philox4x32 with 10 rounds.
        # Source: D. E. Shaw Research, Random123 repository `tests/kat_vectors`
        # (Salmon, Moraes, Dror, and Shaw, SC11 2011).
        vectors = [
            (
                (0x00000000, 0x00000000, 0x00000000, 0x00000000),
                (0x00000000, 0x00000000),
                (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8),
            ),
            (
                (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
                (0xFFFFFFFF, 0xFFFFFFFF),
                (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
            ),
            (
                (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
                (0xA4093822, 0x299F31D0),
                (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
            ),
        ]
        for ctr, key, expected in vectors:
            actual = native._ext.philox4x32_10(*ctr, *key)
            self.assertEqual(actual, expected)

    def test_inv_norm_cdf_full_range_and_tails(self):
        # Cover central region, intermediate tail, and deep extreme tail down to 1e-300.
        central = np.linspace(1e-4, 1.0 - 1e-4, 2001)
        left_tail = np.geomspace(1e-300, 0.08, 400)
        right_tail = 1.0 - np.geomspace(1e-16, 0.08, 300)
        boundary_pts = np.array([
            2.0**-53,
            0.075 - 1e-12,
            0.075,
            0.075 + 1e-12,
            0.5,
            0.925 - 1e-12,
            0.925,
            0.925 + 1e-12,
            1.0 - 2.0**-53,
            math.exp(-25.0) * 0.999999,
            math.exp(-25.0),
            math.exp(-25.0) * 1.000001,
        ])
        probs = np.unique(np.concatenate([left_tail, central, right_tail, boundary_pts]))

        nd = statistics.NormalDist()
        ref = np.array([nd.inv_cdf(float(p)) for p in probs], dtype=np.float64)
        try:
            from scipy.special import ndtri
            ref_scipy = ndtri(probs)
        except ImportError:
            ref_scipy = None

        for backend in backends():
            got = native._ext.inv_norm_cdf(probs, backend=backend)
            abs_err = np.abs(got - ref)
            rel_err = abs_err / np.maximum(np.abs(ref), 1.0)
            self.assertLess(float(np.max(rel_err)), 1e-13, f"backend={backend} max rel err vs stdlib")
            if ref_scipy is not None:
                rel_err_scipy = np.abs(got - ref_scipy) / np.maximum(np.abs(ref_scipy), 1.0)
                self.assertLess(float(np.max(rel_err_scipy)), 1e-13, f"backend={backend} max rel err vs scipy")

            # Exact antisymmetry around 0.5 for dyadic inputs where (1.0 - u) is exact in float64.
            sym_u = np.array([2.0**-53, 2.0**-40, 2.0**-20, 0.0625, 0.125, 0.25, 0.4375])
            z_lo = native._ext.inv_norm_cdf(sym_u, backend=backend)
            z_hi = native._ext.inv_norm_cdf(1.0 - sym_u, backend=backend)
            np.testing.assert_allclose(z_lo, -z_hi, rtol=1e-14, atol=1e-14)

    def test_supplied_shock_parity_with_numpy(self):
        rng = np.random.default_rng(2026)
        cases = [
            (
                "monthly_dividend",
                GBM(spot=100.0, rate=0.04, dividend=0.02, volatility=0.25),
                AsianPut(102.0, tuple((i + 1) / 12.0 for i in range(12)), 1.0),
            ),
            (
                "weekly_52_negative_rate",
                GBM(spot=95.0, rate=-0.015, dividend=0.01, volatility=0.30),
                AsianPut(100.0, tuple((i + 1) / 52.0 for i in range(52)), 1.0),
            ),
            (
                "irregular_schedule",
                GBM(spot=110.0, rate=0.025, dividend=0.03, volatility=0.18),
                AsianPut(108.0, (17 / 365, 61 / 365, 190 / 365, 311 / 365, 1.35), 1.35),
            ),
            (
                "one_fixing_negative_rate",
                GBM(spot=85.0, rate=-0.02, dividend=0.025, volatility=0.22),
                AsianPut(90.0, (1.25,), 1.25),
            ),
        ]

        for name, model, contract in cases:
            shocks = rng.standard_normal((1024, len(contract.fixing_times)))
            ref_summary = path_summaries(model, contract.fixing_times, shocks)
            ref_arith = contract.payoff(model, ref_summary.arithmetic)
            ref_geom = contract.payoff(model, ref_summary.geometric)

            for backend in backends():
                got_arith, got_geom = native.payoffs_from_shocks(model, contract, shocks, backend=backend)
                np.testing.assert_allclose(
                    got_arith, ref_arith, rtol=1e-12, atol=1e-12,
                    err_msg=f"arithmetic mismatch on {name} ({backend})",
                )
                np.testing.assert_allclose(
                    got_geom, ref_geom, rtol=1e-12, atol=1e-12,
                    err_msg=f"geometric mismatch on {name} ({backend})",
                )

    def test_statistical_agreement_with_closed_form_and_numpy(self):
        n_paths = 65536
        fit_native = native.fit_control(self.model, self.monthly, pilot_paths=16384, seed=101)
        fit_numpy = py_fit_control(self.model, self.monthly, pilot_paths=16384, seed=102)

        # 1. Native geometric payoff mean vs closed-form geometric_put within 4 SE.
        # Because IID and geometric_cv share STREAM_PRODUCTION for a given seed,
        # mean(Y_geom) = geometric_put + price_iid - price_cv(beta=1).
        unit_control = replace(fit_native, coefficient=1.0)
        est_iid = native.price_asian(self.model, self.monthly, n_paths=n_paths, seed=202, method="iid")
        est_unit = native.price_asian(
            self.model, self.monthly, n_paths=n_paths, seed=202, method="geometric_cv", control=unit_control
        )
        known_geom = geometric_put(self.model, self.monthly)
        native_geom_mean = known_geom + (est_iid.price - est_unit.price)
        geom_se = math.sqrt(fit_native.variance / n_paths)
        self.assertLessEqual(abs(native_geom_mean - known_geom), 4.0 * geom_se)

        # 2. Native estimates (iid, antithetic, geometric_cv) vs NumPy geometric_cv within 4 combined SEs.
        ref_cv = py_price_asian(
            self.model, self.monthly, n_paths=n_paths, seed=303, method="geometric_cv", control=fit_numpy
        )
        for method in ("iid", "antithetic", "geometric_cv"):
            ctrl = fit_native if method == "geometric_cv" else None
            est = native.price_asian(
                self.model, self.monthly, n_paths=n_paths, seed=404, method=method, control=ctrl
            )
            combined_se = math.hypot(est.standard_error, ref_cv.standard_error)
            self.assertLessEqual(
                abs(est.price - ref_cv.price),
                4.0 * combined_se,
                f"statistical mismatch for method={method}",
            )

    def test_bitwise_identical_across_threads_and_chunk_invariance(self):
        n_paths = 10000
        fit1 = native.fit_control(self.model, self.monthly, pilot_paths=4096, seed=11, threads=1)
        for threads in (2, 3, 4, 6):
            fit_t = native.fit_control(self.model, self.monthly, pilot_paths=4096, seed=11, threads=threads)
            self.assertEqual(fit_t, fit1)

        for method in ("iid", "antithetic", "geometric_cv"):
            ctrl = fit1 if method == "geometric_cv" else None
            est1 = native.price_asian(
                self.model, self.monthly, n_paths=n_paths, seed=22, method=method, control=ctrl, threads=1
            )
            for threads in (2, 3, 4, 6):
                est_t = native.price_asian(
                    self.model, self.monthly, n_paths=n_paths, seed=22, method=method, control=ctrl, threads=threads
                )
                self.assertEqual(est_t, est1)

            # Different chunking granularities must compute the same shocks and agree to rounding error.
            coeff = fit1.coefficient if method == "geometric_cv" else 0.0
            known = geometric_put(self.model, self.monthly) if method == "geometric_cv" else 0.0
            for chunk_obs in (17, 128, 511):
                mean_c, se_c, n_c = raw_price(
                    self.model, self.monthly, n_paths, 22, method=method, coefficient=coeff, known_geometric=known,
                    threads=3, chunk_obs=chunk_obs,
                )
                self.assertEqual(n_c, est1.independent_samples)
                self.assertAlmostEqual(mean_c, est1.price, places=12)
                self.assertAlmostEqual(se_c, est1.standard_error, places=12)

    def test_observations_use_the_documented_counters(self):
        # Rebuild every normal from single Philox blocks: counter (path, block of four fixings, stream), key seed.
        # Words 0 and 1 give two normals by the method of Box and Muller, words 2 and 3 the next two.
        seed = (7 << 32) | 5

        def normals(path, fixings, stream):
            z = []
            for block in range((fixings + 3) // 4):
                words = native._ext.philox4x32_10(path & 0xFFFFFFFF, path >> 32, block, stream,
                                                  seed & 0xFFFFFFFF, seed >> 32)
                for low, high in (words[:2], words[2:]):
                    radius = math.sqrt(-2 * math.log((low + 0.5) * 2.0**-32)) * (-1 if high >> 31 else 1)
                    angle = math.pi * (((high & 0x7FFFFFFF) + 0.5) * 2.0**-31 - 0.5)
                    z += [radius * math.cos(angle), radius * math.sin(angle)]
            return z[:fixings]

        n = 70                                              # one full tile and part of a second
        for contract in (self.monthly, AsianPut(100.0, (0.3, 0.5, 1.0), 1.0), AsianPut(100.0, (1.0,), 1.0)):
            m = len(contract.fixing_times)
            for backend in backends():
                with self.subTest(fixings=m, backend=backend):
                    for first in (0, 2**32 - 33, 2**40 + 1):    # the second run crosses the 32-bit boundary
                        shocks = np.array([normals(first + i, m, 0) for i in range(n)])
                        np.testing.assert_allclose(native._ext.normals(seed, first, n, m, 0, backend), shocks,
                                                   rtol=0, atol=1e-12)
                        up, _ = native.payoffs_from_shocks(self.model, contract, shocks)
                        down, _ = native.payoffs_from_shocks(self.model, contract, -shocks)
                        for method, values in (("iid", up), ("antithetic", 0.5 * (up + down))):
                            paths = n if method == "iid" else 2 * n
                            mean, error, count = raw_price(self.model, contract, paths, seed, method=method,
                                                           backend=backend, first_obs=first)
                            self.assertEqual(count, n)
                            self.assertAlmostEqual(mean, values.mean(), delta=1e-11)
                            self.assertAlmostEqual(error, values.std(ddof=1) / math.sqrt(n), delta=1e-11)
                    shocks = np.array([normals(i, m, 1) for i in range(n)])
                    x, y = native.payoffs_from_shocks(self.model, contract, shocks)
                    covariance = np.cov(x, y)
                    fit = native._ext.fit_control(*parameters(self.model, contract), n, seed, backend=backend)
                    np.testing.assert_allclose(fit[1:], (covariance[1, 1], covariance[0, 1]), rtol=1e-11)

    def test_normals_have_the_right_moments(self):
        # The grid of 2^32 radii makes E[Z^2] too small by log(2) / 2^33 = 8.1e-11, far below any sampling error.
        z = np.concatenate([native._ext.normals(12, 512 * i, 512, 40) for i in range(400)])
        n = z.size
        for power, exact, variance in ((1, 0, 1), (2, 1, 2), (3, 0, 15), (4, 3, 96), (6, 15, 10170)):
            self.assertLess(abs(np.mean(z**power) - exact), 4.5 * math.sqrt(variance / n), power)
        correlation = z.T @ z / len(z) - np.eye(40)
        self.assertLess(np.abs(correlation).max(), 5 * math.sqrt(2 / len(z)))
        self.assertLess(np.abs(z).max(), 6.77)

    def test_large_steps(self):
        # Steps above 1/2 use the exponential of a running sum instead of a running product.
        for volatility in (0.9, 3.0, 12.0):
            model = replace(self.model, volatility=volatility)
            shocks = native._ext.normals(3, 0, 500, 12)
            up, geometric = native.payoffs_from_shocks(model, self.monthly, shocks)
            down, _ = native.payoffs_from_shocks(model, self.monthly, -shocks)
            for backend in backends():
                for method, values in (("iid", up), ("antithetic", 0.5 * (up + down)), ("geometric_cv", up - geometric)):
                    paths = 1000 if method == "antithetic" else 500
                    mean = raw_price(model, self.monthly, paths, 3, method=method, coefficient=1.0, backend=backend)[0]
                    self.assertAlmostEqual(mean, values.mean(), delta=1e-11)

    def test_a_run_can_be_split(self):
        # Two halves of the stream, merged by hand, are the whole run: no observation is lost or used twice.
        first, second = (raw_price(self.model, self.monthly, 5000, 3, first_obs=k) for k in (0, 5000))
        whole = raw_price(self.model, self.monthly, 10000, 3)
        self.assertAlmostEqual(whole[0], 0.5 * (first[0] + second[0]), delta=1e-12)

    def test_parallel_tasks(self):
        run = native._ext._parallel_tasks
        for threads in (1, 2, 6, 50):
            self.assertEqual(run(40, threads, -1, 100), [1] * 40)       # each task exactly once
            with self.assertRaisesRegex(RuntimeError, "task failed"):   # an exception reaches the caller
                run(40, threads, 7, 100)
            for allowed in (0, 1):                                      # the system refuses threads
                self.assertEqual(run(40, threads, -1, allowed), [1] * 40)
        self.assertEqual(run(0, 4, -1, 100), [])

    def test_avx2_and_scalar_backends_agree(self):
        if "avx2" not in backends():
            self.skipTest("AVX2 backend not available on this host")

        fit_s = native._ext.fit_control(
            *parameters(self.model, self.monthly), 4096, 55, threads=1, backend="scalar",
        )
        fit_a = native._ext.fit_control(
            *parameters(self.model, self.monthly), 4096, 55, threads=1, backend="avx2",
        )
        for s_val, a_val in zip(fit_s, fit_a):
            self.assertAlmostEqual(a_val, s_val, delta=1e-12 * max(1.0, abs(s_val)))

        known = geometric_put(self.model, self.monthly)
        for method in ("iid", "antithetic", "geometric_cv"):
            res_s = raw_price(
                self.model, self.monthly, 8192, 66, method=method, coefficient=fit_s[0], known_geometric=known,
                threads=1, backend="scalar",
            )
            res_a = raw_price(
                self.model, self.monthly, 8192, 66, method=method, coefficient=fit_s[0], known_geometric=known,
                threads=1, backend="avx2",
            )
            self.assertEqual(res_a[2], res_s[2])
            self.assertAlmostEqual(res_a[0], res_s[0], delta=1e-12 * max(1.0, abs(res_s[0])))
            self.assertAlmostEqual(res_a[1], res_s[1], delta=1e-12 * max(1.0, abs(res_s[1])))

    def test_standard_error_calibration(self):
        # Across 250 independent runs of 2,000 paths, the empirical spread of estimates
        # should match the mean reported SE within 15% (sampling SD of ratio is ~4.5%).
        fit = native.fit_control(self.model, self.monthly, pilot_paths=4096, seed=1)
        n_runs = 250
        n_paths = 2000
        for method in ("iid", "antithetic", "geometric_cv"):
            ctrl = fit if method == "geometric_cv" else None
            prices = np.empty(n_runs, dtype=np.float64)
            ses = np.empty(n_runs, dtype=np.float64)
            for k in range(n_runs):
                est = native.price_asian(
                    self.model, self.monthly, n_paths=n_paths, seed=1000 + k, method=method, control=ctrl
                )
                prices[k] = est.price
                ses[k] = est.standard_error
            empirical_sd = float(np.std(prices, ddof=1))
            mean_reported_se = float(np.mean(ses))
            ratio = empirical_sd / mean_reported_se
            self.assertLess(
                abs(ratio - 1.0),
                0.15,
                f"SE calibration mismatch for {method}: emp_sd={empirical_sd:.6f}, mean_se={mean_reported_se:.6f}",
            )

    def test_error_cases(self):
        fit = native.fit_control(self.model, self.monthly, pilot_paths=512, seed=42)

        with self.assertRaises(ValueError):
            native.price_asian(self.model, self.monthly, n_paths=100, seed=1, method="bogus")

        for bad_antithetic in (2, 3, 5, 101):
            with self.assertRaises(ValueError):
                native.price_asian(self.model, self.monthly, n_paths=bad_antithetic, seed=1, method="antithetic")

        with self.assertRaises(ValueError):
            native.price_asian(self.model, self.monthly, n_paths=100, seed=1, method="geometric_cv")

        with self.assertRaises(ValueError):
            native.price_asian(
                replace(self.model, rate=0.05), self.monthly,
                n_paths=100, seed=99, method="geometric_cv", control=fit,
            )

        with self.assertRaises(ValueError):
            native.price_asian(
                self.model, replace(self.monthly, strike=95.0),
                n_paths=100, seed=99, method="geometric_cv", control=fit,
            )

        with self.assertRaises(ValueError):
            native.price_asian(
                self.model, self.monthly,
                n_paths=100, seed=42, method="geometric_cv", control=fit,
            )

        with self.assertRaises(ValueError):
            native.price_asian(
                self.model, self.monthly,
                n_paths=100, seed=99, method="geometric_cv", control=replace(fit, coefficient=float("nan")),
            )

        for bad_n in (True, 0, 1, -4, 2.5):
            with self.assertRaises(ValueError):
                native.price_asian(self.model, self.monthly, n_paths=bad_n, seed=1)
            with self.assertRaises(ValueError):
                native.fit_control(self.model, self.monthly, pilot_paths=bad_n, seed=1)

        for bad_threads in (0, -1, True):
            with self.assertRaises(ValueError):
                native.price_asian(self.model, self.monthly, n_paths=100, seed=1, threads=bad_threads)

        for bad_seed in (-1, True):
            with self.assertRaises(ValueError):
                native.price_asian(self.model, self.monthly, n_paths=100, seed=bad_seed)


@unittest.skipUnless(native.available(), "optional native extension mcpricing._native is not built")
class SmoothedRemainderTests(unittest.TestCase):
    MONTHLY = tuple((i + 1) / 12 for i in range(12))
    ROUGH = Heston(rate=0.0, v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)

    def law(self, model, times, n, rng):
        return [np.array(x)[:, 0] for x in zip(*return_moments(model, times, (1,), n, rng, "exact"))]

    def compare(self, spot, strike, means, sds, normals, tolerance=2e-11):
        expected = numpy_remainder(spot, strike, means, sds, normals)
        for backend in backends():
            got = native._ext.smoothed_remainder(spot, strike, means, sds, normals, 1e-7, 1, backend)
            # NumPy's rounding is relative to A(top) - 1, about the square root of the value, not to the value.
            scale = np.sqrt(expected * expected.mean()) + expected.mean() * 1e-3 + expected
            self.assertLess(np.max(np.abs(got - expected) / scale), tolerance, backend)
            self.assertAlmostEqual(got.mean() / expected.mean(), 1, delta=1e-12)
            direct = native._ext.smoothed_remainder(spot, strike, means, sds, normals, 1e-7, 1, backend, series=False)
            self.assertLess(np.max(np.abs(direct - expected) / scale), tolerance, backend)
        return expected

    def test_equals_numpy(self):
        rng = np.random.default_rng(1)
        ten_years = tuple((i + 1) / 12 for i in range(120))
        for model, times in ((Heston(), self.MONTHLY), (self.ROUGH, self.MONTHLY), (Heston(), ten_years)):
            means, sds = self.law(model, times, 1003, rng)          # not a multiple of the tile
            for strike in (80.0, 100.0, 120.0):
                with self.subTest(model=model, fixings=len(times), strike=strike):
                    self.compare(100.0, strike, means, sds, rng.standard_normal(means.shape))

    def test_wide_bands_use_the_direct_method(self):
        # Volatility 250%: beta (top - low) exceeds the limit of the Taylor series on most paths.
        gaps = np.full((12, 1), 1 / 12)
        shape = (12, 500)
        normals = np.random.default_rng(2).standard_normal(shape)
        self.compare(100.0, 90.0, np.broadcast_to(-0.5 * 2.5**2 * gaps, shape),
                     np.broadcast_to(2.5 * np.sqrt(gaps), shape), normals)

    def test_taylor_switch_rejects_large_bands_and_spikes(self):
        # Long horizon with high vol and a path with one huge fixing: P_10(d) can have no real root
        # and Newton steps can bounce into |d * beta| <= 0.25 unless the boundary sign is checked.
        m = 120
        gaps = np.full((m, 1), 1.0 / 12.0)
        vol = 0.25
        mu = np.broadcast_to(-0.5 * vol**2 * gaps, (m, 4))
        sd = np.broadcast_to(vol * np.sqrt(gaps), (m, 4))
        z = np.zeros((m, 4))
        z[0, 0] = 83.13662732546509
        z[1, 0] = -z[0, 0]
        for z_case in (z, np.repeat(z[:, :1], 4, axis=1)):
            self.compare(100.0, 100.0, mu, sd, z_case)

        rng = np.random.default_rng(12345)
        mu_hi = np.broadcast_to(-0.5 * 2.0**2 * gaps, (m, 2000))
        sd_hi = np.broadcast_to(2.0 * np.sqrt(gaps), (m, 2000))
        z_hi = rng.standard_normal((m, 2000))
        got_s = native._ext.smoothed_remainder(100.0, 100.0, mu_hi, sd_hi, z_hi, 1e-7, 1, "scalar", series=True)
        got_d = native._ext.smoothed_remainder(100.0, 100.0, mu_hi, sd_hi, z_hi, 1e-7, 1, "scalar", series=False)
        self.assertTrue(np.all(got_s >= 0.0))
        np.testing.assert_allclose(got_s, got_d, rtol=1e-11, atol=1e-12)

    def test_extreme_overflow_and_underflow_match_numpy(self):
        # Extreme spike where exp(-0.5 * x^2) underflows to 0 (must not clamp at exp(-708))
        # and where exp(alpha + beta * top) overflows (must raise ArithmeticError, not return NaN).
        mu = np.zeros((12, 1))
        sd = np.ones((12, 1))
        z_under = np.zeros((12, 1))
        z_under[0, 0], z_under[1, 0] = 600.0, -600.0
        for backend in backends():
            got = native._ext.smoothed_remainder(100.0, 100.0, mu, sd, z_under, 1e-7, 1, backend)
            self.assertEqual(float(got[0]), 0.0, backend)

        z_over = np.zeros((12, 1))
        z_over[0, 0], z_over[1, 0] = 800.0, -800.0
        for backend in backends():
            with self.assertRaises(ArithmeticError, msg=backend):
                native._ext.smoothed_remainder(100.0, 100.0, mu, sd, z_over, 1e-7, 1, backend)

    def test_values_against_exact_arithmetic(self):
        # The same integral in 40-digit arithmetic: the kernel is accurate to 1e-12 of each value.
        rng = np.random.default_rng(3)
        means, sds = self.law(self.ROUGH, self.MONTHLY, 40, rng)
        normals = rng.standard_normal(means.shape)
        got = native.smoothed_remainder(100.0, 100.0, means, sds, normals)
        for i in range(means.shape[1]):
            exact = decimal_remainder(100.0, 100.0, means[:, i], sds[:, i], normals[:, i])
            self.assertAlmostEqual(got[i] / exact, 1, delta=1e-12)

    def test_layouts_threads_and_known_paths(self):
        rng = np.random.default_rng(4)
        means, sds = self.law(Heston(), self.MONTHLY, 5000, rng)
        normals = rng.standard_normal(means.shape)
        # No variance left: G is known, above or below the strike.
        sds[:, 7:11] = 0
        means[:, 7:9] = 0.05
        sds[:, 20] *= 1e-6
        expected = self.compare(100.0, 101.0, means, sds, normals)
        self.assertTrue(np.all(expected[[7, 8]] == 0))
        whole = native.smoothed_remainder(100.0, 101.0, means, sds, normals)
        for threads in (2, 3, 6):
            self.assertTrue(np.array_equal(native.smoothed_remainder(100.0, 101.0, means, sds, normals, threads=threads), whole))
        for change in (np.asfortranarray, lambda a: a[:, ::-1][:, ::-1].copy(), lambda a: np.repeat(a, 2, axis=1)[:, ::2]):
            self.assertTrue(np.array_equal(native.smoothed_remainder(100.0, 101.0, *map(change, (means, sds, normals))), whole))
        row = np.broadcast_to(sds[:, :1], sds.shape)
        self.assertTrue(np.array_equal(native.smoothed_remainder(100.0, 101.0, means, row, normals),
                                       native.smoothed_remainder(100.0, 101.0, means, row.copy(), normals)))

    def test_errors(self):
        good = np.ones((3, 5))
        with self.assertRaises(ArithmeticError):
            native.smoothed_remainder(100.0, 100.0, good * np.nan, good, good)
        with self.assertRaises(ValueError):
            native.smoothed_remainder(100.0, 100.0, good, good[:, :4], good)
        self.assertEqual(native.smoothed_remainder(100.0, 100.0, good[:, :0], good[:, :0], good[:, :0]).shape, (0,))
        with mock.patch.object(native, "_ext", None), self.assertRaises(RuntimeError):
            native.smoothed_remainder(100.0, 100.0, good, good, good)


@unittest.skipUnless(native.available(), "optional native extension mcpricing._native is not built")
class QuadraticExponentialTests(unittest.TestCase):
    TIMES = (0.1, 0.25, 0.5, 1.0)
    # The variance of the second model often reaches zero, so most vectors mix the two branches.
    MODELS = Heston(dividend=0.01), Heston(rate=0.0, v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)

    def numpy_moments(self, model, normals):
        pairs = return_moments(model, self.TIMES, (normals.shape[1],), normals.shape[2], None, "qe", normals)
        return [np.array(x)[:, 0] for x in zip(*pairs)]

    def kernel(self, model, normals, **options):
        gaps = np.diff(self.TIMES, prepend=0.0)
        return native._ext.qe_moments(model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi,
                                      model.rho, gaps, normals, **options)

    def test_equals_numpy(self):
        rng = np.random.default_rng(5)
        for model in self.MODELS:
            for steps in (1, 3):
                normals = rng.standard_normal((len(self.TIMES), steps, 1003))       # not a multiple of the tile
                normals[0, 0, :6] = 0.0, -0.0, 6.7, -6.7, 9.0, -9.0
                expected = self.numpy_moments(model, normals)
                for backend in backends():
                    with self.subTest(model=model, steps=steps, backend=backend):
                        for got, value in zip(self.kernel(model, normals, backend=backend), expected):
                            self.assertLess(np.max(np.abs(got - value)), 1e-12)

    def test_layouts_and_threads(self):
        normals = np.random.default_rng(6).standard_normal((len(self.TIMES), 2, 5000))
        whole = native.qe_moments(self.MODELS[1], self.TIMES, normals)
        reordered = np.ascontiguousarray(normals.transpose(2, 0, 1)).transpose(1, 2, 0)
        for other in (native.qe_moments(self.MODELS[1], self.TIMES, normals, threads=3),
                      native.qe_moments(self.MODELS[1], self.TIMES, reordered),
                      native.qe_moments(self.MODELS[1], self.TIMES, np.asfortranarray(normals))):
            for a, b in zip(whole, other):
                self.assertTrue(np.array_equal(a, b))

    def test_works_inside_the_smooth_qmc_remainder(self):
        model = self.MODELS[0]
        dimension, plain = heston_remainder(model, self.TIMES, (100.0,), steps=2, backend="numpy")
        _, compiled = heston_remainder(model, self.TIMES, (100.0,), steps=2,
                                       moments=lambda z: native.qe_moments(model, self.TIMES, z), backend="native")
        z = np.random.default_rng(7).standard_normal((500, dimension))
        self.assertAlmostEqual(compiled(z)[0].mean() / plain(z)[0].mean(), 1, delta=1e-11)

    def test_errors(self):
        good = np.zeros((len(self.TIMES), 1, 5))
        for bad in (good[:2], good[:, 0], good[:, :0]):
            with self.assertRaises(ValueError):
                native.qe_moments(self.MODELS[0], self.TIMES, bad)
        self.assertTrue(np.all(np.isnan(native.qe_moments(self.MODELS[0], self.TIMES, good * np.nan)[0])))
        # Steps of 20 years with a positive correlation, too long in the quadratic and in the exponential branch.
        for theta in (1.0, 0.01):
            model = Heston(v0=theta, theta=theta, kappa=5.0, xi=0.5, rho=0.9)
            with self.assertRaisesRegex(ValueError, "martingale"):
                list(return_moments(model, (20.0,), (1,), 5, None, "qe", good[:1]))
            for backend in backends():
                with self.assertRaisesRegex(ValueError, "martingale"):
                    native._ext.qe_moments(model.rate, model.dividend, model.v0, model.kappa, model.theta, model.xi,
                                           model.rho, [20.0], good[:1], backend=backend)
        with mock.patch.object(native, "_ext", None), self.assertRaises(RuntimeError):
            native.qe_moments(self.MODELS[0], self.TIMES, good)


@unittest.skipUnless(native.available(), "optional native extension mcpricing._native is not built")
class HestonKnownPartTests(unittest.TestCase):
    CASES = (
        ("B-100", Heston(rate=0.0, v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711),
         AsianPut(100.0, tuple((i + 1) / 12 for i in range(12)), 1.0), 3.3676096268252745),
        ("B-80", Heston(rate=0.0, v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711),
         AsianPut(80.0, tuple((i + 1) / 12 for i in range(12)), 1.0), 0.22136363777258054),
        ("C-100", Heston(rate=0.0, v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9),
         AsianPut(100.0, tuple((i + 1) / 12 for i in range(12)), 1.0), 3.2834861130265096),
        ("C-80", Heston(rate=0.0, v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9),
         AsianPut(80.0, tuple((i + 1) / 12 for i in range(12)), 1.0), 0.7894279524181684),
        ("pos-rho", Heston(rate=0.04, dividend=0.01, v0=0.05, kappa=2.5, theta=0.04, xi=0.4, rho=0.65),
         AsianPut(100.0, tuple((i + 1) / 6 for i in range(6)), 1.0), 4.369042288807933),
        ("irregular", Heston(spot=85.0, rate=0.05, dividend=0.02, v0=0.06, kappa=1.2, theta=0.04, xi=0.6, rho=-0.75),
         AsianPut(90.0, (0.05, 0.17, 0.41, 0.88, 1.33, 2.0), 2.0), 5.414815293648621),
    )

    def test_matches_python_and_40_digit_reference(self):
        for name, model, contract, ref in self.CASES:
            with self.subTest(case=name):
                got = native.heston_known_part(model, contract)
                py_val = numpy_heston_known(model, contract)
                self.assertAlmostEqual(got, ref, delta=1e-13 * model.spot)
                self.assertAlmostEqual(got, py_val, delta=1e-13 * model.spot)
                derivs = native.heston_known_derivatives(model, contract)
                py_greeks = numpy_heston_known_greeks(model, contract)
                np.testing.assert_allclose(derivs, py_greeks[:3], rtol=0.0, atol=1e-11 * model.spot)

    def test_multi_strike_matches_single(self):
        model = self.CASES[0][1]
        times = self.CASES[0][2].fixing_times
        strikes = (80.0, 100.0, 120.0)
        got = native.heston_known_parts(model, times, strikes)
        expected = [numpy_heston_known(model, AsianPut(k, times, times[-1])) for k in strikes]
        np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-13 * model.spot)

    def test_infinite_moment_raises_arithmetic_error(self):
        # High vol-of-vol over long maturity with positive rho blows up the c = -0.5 moment.
        model = Heston(v0=0.5, kappa=0.2, theta=0.5, xi=3.0, rho=0.8)
        contract = AsianPut(100.0, (5.0, 10.0), 10.0)
        with self.assertRaises(ArithmeticError):
            native.heston_known_part(model, contract)
        with mock.patch.object(native, "_ext", None), self.assertRaises(RuntimeError):
            native.heston_known_part(self.CASES[0][1], self.CASES[0][2])


@unittest.skipUnless(native.available(), "optional native extension mcpricing._native is not built")
class RemainderDerivativesTests(unittest.TestCase):
    MONTHLY = tuple((i + 1) / 12 for i in range(12))
    ROUGH = Heston(rate=0.0, v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)

    def test_equals_numpy_across_models_and_dead_paths(self):
        rng = np.random.default_rng(19)
        cases = (
            ("gbm", GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25), self.MONTHLY),
            ("gbm-wide", GBM(spot=100.0, rate=0.0, dividend=0.0, volatility=2.5), self.MONTHLY),
            ("heston-rough", self.ROUGH, self.MONTHLY),
        )
        for name, model, times in cases:
            gaps = np.diff(times, prepend=0.0)
            n = 503
            if isinstance(model, GBM):
                shape = (len(gaps), n)
                means = np.broadcast_to(((model.rate - model.dividend - 0.5 * model.volatility**2) * gaps)[:, None], shape)
                sds = np.broadcast_to((model.volatility * np.sqrt(gaps))[:, None], shape)
                normals = rng.standard_normal(shape)
            else:
                parts = [(mu[0], sd[0], rng.standard_normal(n))
                         for mu, sd in return_moments(model, times, (1,), n, rng, "exact")]
                means, sds, normals = (np.array(x) for x in zip(*parts))
                sds[:, 5:8] = 0.0
                means[:, 5:7] = 0.05
            sm, ss = scale_moments(model, gaps, means, sds)
            for strike in (80.0, 100.0, 120.0):
                expected = numpy_remainder_derivatives(model.spot, strike, means, sds, normals, sm, ss)
                for backend in backends():
                    with self.subTest(case=name, strike=strike, backend=backend):
                        got = native._ext.remainder_derivatives(model.spot, strike, means, sds, normals, sm, ss,
                                                                1e-7, 1, backend, True)
                        np.testing.assert_allclose(got.mean(axis=1), expected.mean(axis=1), rtol=1e-11, atol=1e-12)
                        scale = np.maximum(np.abs(expected), np.abs(expected).mean(axis=1, keepdims=True) * 1e-3 + 1e-12)
                        self.assertLess(float(np.max(np.abs(got - expected) / scale)), 1e-9)

        # Non-proportional scale_sds exercises nonzero scale_loading (q_j != 0) in Taylor terms k >= 3.
        z2 = rng.standard_normal((4, 200))
        m2 = np.full((4, 200), 0.01)
        s2 = np.full((4, 200), 0.2)
        sm2 = np.outer([0.3, 0.0, -0.1, 0.0], np.ones(200))
        ss2 = np.outer([1.0, 0.0, 0.2, 0.0], np.ones(200))
        exp2 = numpy_remainder_derivatives(100.0, 103.0, m2, s2, z2, sm2, ss2)
        for backend in backends():
            got2 = native._ext.remainder_derivatives(100.0, 103.0, m2, s2, z2, sm2, ss2, 1e-7, 1, backend, True)
            np.testing.assert_allclose(got2, exp2, rtol=1e-11, atol=1e-12)

        # Threads and missing extension checks
        shape = (3, 100)
        z = rng.standard_normal(shape)
        a = np.full(shape, 0.01)
        s = np.full(shape, 0.1)
        ref = native.remainder_derivatives(100.0, 100.0, a, s, z, a, s, threads=1)
        self.assertTrue(np.array_equal(native.remainder_derivatives(100.0, 100.0, a, s, z, a, s, threads=3), ref))
        with mock.patch.object(native, "_ext", None), self.assertRaises(RuntimeError):
            native.remainder_derivatives(100.0, 100.0, a, s, z, a, s)


@unittest.skipUnless(native.available(), "optional native extension mcpricing._native is not built")
class PublicBackendParityTests(unittest.TestCase):
    MONTHLY = tuple((i + 1) / 12 for i in range(12))
    GBM_MODEL = GBM(spot=100.0, rate=0.03, dividend=0.01, volatility=0.25)
    HESTON_MODEL = Heston(rate=0.0, v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
    CONTRACT = AsianPut(100.0, MONTHLY, 1.0)

    def test_price_heston_asian_backend_parity(self):
        for scheme, steps in (("exact", 1), ("exact", 2), ("qe", 1), ("qe", 2), ("euler", 2)):
            with self.subTest(scheme=scheme, steps=steps):
                ref = price_heston_asian(self.HESTON_MODEL, self.CONTRACT, n_paths=512, seed=17,
                                         steps=steps, scheme=scheme, backend="numpy")
                got = price_heston_asian(self.HESTON_MODEL, self.CONTRACT, n_paths=512, seed=17,
                                         steps=steps, scheme=scheme, backend="native")
                self.assertAlmostEqual(got.price, ref.price, delta=1e-10)
                self.assertAlmostEqual(got.standard_error, ref.standard_error, delta=1e-10)
                self.assertAlmostEqual(got.known_part, ref.known_part, delta=1e-10)

    def test_price_with_greeks_backend_parity(self):
        for name, model, scheme in (("gbm", self.GBM_MODEL, "exact"),
                                    ("heston-exact", self.HESTON_MODEL, "exact"),
                                    ("heston-qe", self.HESTON_MODEL, "qe")):
            with self.subTest(case=name):
                ref = price_with_greeks(model, self.CONTRACT, n_paths=512, seed=23, scheme=scheme, block_size=200, backend="numpy")
                got = price_with_greeks(model, self.CONTRACT, n_paths=512, seed=23, scheme=scheme, block_size=200, backend="native")
                for a, b in zip((got.price, got.delta, got.gamma, got.vega),
                                (ref.price, ref.delta, ref.gamma, ref.vega)):
                    self.assertAlmostEqual(a, b, delta=1e-10)
                for a, b in zip(got.standard_errors, ref.standard_errors):
                    self.assertAlmostEqual(a, b, delta=1e-10)
                for a, b in zip(got.known, ref.known):
                    self.assertAlmostEqual(a, b, delta=1e-10)

    def test_smooth_rqmc_backend_parity(self):
        for name, model in (("gbm", self.GBM_MODEL), ("heston", self.HESTON_MODEL)):
            with self.subTest(case=name):
                ref = price_asian_smooth_rqmc(model, self.CONTRACT, 64, 4, seed=31, backend="numpy")
                got = price_asian_smooth_rqmc(model, self.CONTRACT, 64, 4, seed=31, backend="native")
                self.assertAlmostEqual(got.price, ref.price, delta=1e-10)
                self.assertAlmostEqual(got.standard_error, ref.standard_error, delta=1e-10)

    def test_pure_python_fallback_when_extension_missing(self):
        ref_h = price_heston_asian(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5, backend="numpy")
        ref_g = price_with_greeks(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5, backend="numpy")
        ref_q = price_asian_smooth_rqmc(self.HESTON_MODEL, self.CONTRACT, 32, 2, seed=5, backend="numpy")
        with mock.patch.object(native, "_ext", None):
            self.assertEqual(price_heston_asian(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5), ref_h)
            self.assertEqual(price_with_greeks(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5), ref_g)
            self.assertEqual(price_asian_smooth_rqmc(self.HESTON_MODEL, self.CONTRACT, 32, 2, seed=5), ref_q)
            with self.assertRaises(RuntimeError):
                price_heston_asian(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5, backend="native")
            with self.assertRaises(RuntimeError):
                price_with_greeks(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5, backend="native")
            with self.assertRaises(RuntimeError):
                price_asian_smooth_rqmc(self.HESTON_MODEL, self.CONTRACT, 32, 2, seed=5, backend="native")
        with self.assertRaises(ValueError):
            price_heston_asian(self.HESTON_MODEL, self.CONTRACT, n_paths=128, seed=5, backend="bogus")


def decimal_remainder(spot, strike, means, sds, normals):
    """conditioning.smoothed_remainder for one path, written from its formulas in 40-digit arithmetic."""
    with localcontext() as context:
        context.prec = 40
        m = len(means)
        means, sds, normals = ([Decimal(float(x)) for x in a] for a in (means, sds, normals))
        weights = [Decimal(m - j) / m for j in range(m)]
        start = (Decimal(spot) / Decimal(strike)).ln()
        s = sum((w * sd)**2 for w, sd in zip(weights, sds)).sqrt()
        direction = [w * sd / s for w, sd in zip(weights, sds)]
        along = sum(u * z for u, z in zip(direction, normals))
        alpha = list(accumulate((a + sd * (z - u * along) for a, sd, z, u in zip(means, sds, normals, direction)),
                                initial=start))[1:]
        beta = list(accumulate(sd * u for sd, u in zip(sds, direction)))
        average = lambda x, power=0: sum(b**power * (a + b * x).exp() for a, b in zip(alpha, beta)) / m
        top = low = -(start + sum(w * a for w, a in zip(weights, means))) / s
        for _ in range(8):
            low -= (average(low) - 1) / average(low, 1)
        half, total = (top - low) / 2, Decimal(0)
        for node, weight in zip(NODES, WEIGHTS):
            x = low + half * (1 + Decimal(float(node)))
            total += Decimal(float(weight)) * (average(x) - 1) * (-x * x / 2).exp()
        return float(Decimal(strike) * half * total) / math.sqrt(2 * math.pi)


if __name__ == "__main__":
    unittest.main()
