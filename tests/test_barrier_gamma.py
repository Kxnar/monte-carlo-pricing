"""Independent integration of the first move, including discarded paths."""

import math
import unittest

import numpy as np

from mcpricing.barrier import DownAndOutPut, barrier_put_reference, estimate_likelihood_ratio
from mcpricing.barrier_gamma import estimate_barrier_gamma, paired_observations
from mcpricing.gbm import GBM

try:
    from scipy.integrate import quad
except ImportError:
    quad = None


class BarrierGammaTests(unittest.TestCase):
    model = GBM(100, .03, .01, .21)
    put = DownAndOutPut(105, 86, (.125, .377, .6, 1.), 1.)

    def test_one_check_needs_no_draws(self):
        for barrier in (5, 70, 99):
            put = DownAndOutPut(105, barrier, (1.,), 1.)
            ref = barrier_put_reference(self.model, put)
            result = estimate_barrier_gamma(self.model, put, n_paths=777, seed=42)
            for name in ("price", "delta", "gamma"):
                self.assertAlmostEqual(getattr(result, name), getattr(ref, name), delta=5e-13)
                self.assertEqual(getattr(result, name + "_se"), 0)
            self.assertEqual(result.normal_draws, 0)
            self.assertEqual(result.independent_samples, 0)

    def test_sampled_side_reproduces_existing_estimator(self):
        args = dict(n_paths=8192, seed=15)
        ref = estimate_likelihood_ratio(self.model, self.put, **args)
        result = estimate_barrier_gamma(self.model, self.put, method="score", **args)
        for name in ("price", "price_se", "delta", "delta_se"):
            self.assertAlmostEqual(getattr(result, name), getattr(ref, name), delta=2e-13)
        self.assertEqual(result.normal_draws, 8192 * 4)

    @unittest.skipUnless(quad, "requires SciPy for independent integration")
    def test_integrate_conditional_density_independently(self):
        # Compute all spots after the first as *multiples* of S_1. Integrate
        # over S_1 directly, differentiating its density, not the payoff.
        rng = np.random.default_rng(817)
        model, put = self.model, self.put
        z = rng.normal(size=(96, 4))
        _, actual = paired_observations(model, put, z)
        dt = np.diff(put.monitoring_times, prepend=0.)
        drift = model.rate - model.dividend - .5 * model.volatility**2
        sd = model.volatility * math.sqrt(dt[0])
        for i, draws in enumerate(z):
            factors = [1.]
            for u, step in zip(draws[1:], dt[1:]):
                factors.append(factors[-1] * math.exp(drift*step + model.volatility*math.sqrt(step)*u))
            lo = max(put.barrier / factor for factor in factors)
            hi = put.strike / factors[-1]
            if hi <= lo:
                np.testing.assert_array_equal(actual[:, i], np.zeros(3))
                continue

            def price(spot):
                def integrand(s1):
                    normal = (math.log(s1 / spot) - drift * dt[0]) / sd
                    density = math.exp(-.5 * normal**2) / (math.sqrt(2 * math.pi) * s1 * sd)
                    return (put.strike - factors[-1] * s1) * density
                return math.exp(-model.rate * put.maturity) * quad(integrand, lo, hi, epsabs=1e-13)[0]

            # Fourth-order central differences of the independent integral.
            h = .02
            a, b, c, d, e = [price(model.spot + j * h) for j in range(-2, 3)]
            delta = (a - 8*b + 8*d - e) / (12*h)
            gamma = (-a + 16*b - 30*c + 16*d - e) / (12*h*h)
            np.testing.assert_allclose(actual[:, i], (c, delta, gamma), rtol=0, atol=2e-10)

    @unittest.skipUnless(quad, "requires SciPy for a near-coincident strike and barrier")
    def test_tiny_payoff_band(self):
        # Avoid the subtraction of two nearly equal put prices in the oracle.
        put = DownAndOutPut(99 + 2**-23, 99, (1.,), 1.)
        model = self.model
        sd = model.volatility
        drift = model.rate - model.dividend - sd**2 / 2
        width = put.strike - put.barrier
        result = estimate_barrier_gamma(model, put, n_paths=10, seed=1)
        for k, name in enumerate(("price", "delta", "gamma")):
            def integrand(t):
                x = put.barrier + t * width
                z = (math.log(x / model.spot) - drift) / sd
                density = math.exp(-model.rate - z*z/2) / (x*sd*math.sqrt(2*math.pi))
                score = (1, z/(sd*model.spot), (z*z-1-sd*z)/(sd*model.spot)**2)[k]
                return density * (1-t) * score
            expected = width**2 * quad(integrand, 0., 1.)[0]
            self.assertAlmostEqual(getattr(result, name) / expected, 1, delta=1e-11)

    def test_small_first_step_at_the_money(self):
        # Barrier over 10,000 standard deviations away. The vanilla put price
        # reduces to a single erf without subtracting two near-halves.
        put = DownAndOutPut(100, 90, (1.,), 1.)
        for sigma in (1e-14, 1e-9, 1e-5):
            model = GBM(100, 0, 0, sigma)
            price = estimate_barrier_gamma(model, put, n_paths=2, seed=1).price
            expected = 100 * math.erf(sigma / math.sqrt(8.))
            self.assertAlmostEqual(price / expected, 1., delta=1e-12)

    @unittest.skipUnless(quad, "requires SciPy for a scaled tail integral")
    def test_remote_payoff_does_not_overflow(self):
        # A forward above float64 range can coexist with a finite put
        # price. Integrate the bounded payoff, scaled to order one.
        model = GBM(100., 0., -800., 40.)
        put = DownAndOutPut(100., math.exp(-4.) * 100, (1.,), 1.)
        result = estimate_barrier_gamma(model, put, n_paths=2, seed=1)
        def integrand(x):
            return -math.expm1(x) * math.exp(-x*x / 3200)
        expected = 100 * quad(integrand, -4., 0.)[0] / (40 * math.sqrt(2*math.pi))
        self.assertAlmostEqual(result.price / expected, 1., delta=2e-12)

    def test_integration_removes_first_draw_only(self):
        draws = np.random.default_rng(3).normal(size=(91, 4))
        sampled, integrated = paired_observations(self.model, self.put, draws)
        draws[:, 0] += 10
        other, repeated = paired_observations(self.model, self.put, draws)
        np.testing.assert_array_equal(integrated, repeated)
        self.assertTrue(np.any(sampled != other))
        self.assertEqual(np.max(other), 0)
        self.assertTrue(np.any(integrated[0] == 0))

    def test_blocks_and_quadrature(self):
        model, put = self.model, self.put
        ref = barrier_put_reference(model, put)
        args = dict(n_paths=50003, seed=42)
        for method in ("conditional", "score"):
            result = estimate_barrier_gamma(model, put, method=method, **args)
            other = estimate_barrier_gamma(model, put, method=method, block_size=253, **args)
            for name in ("price", "delta", "gamma"):
                self.assertAlmostEqual(getattr(result, name), getattr(other, name), delta=1e-13)
                self.assertLess(abs(getattr(result, name)-getattr(ref, name)), 5*getattr(result, name+"_se"))
            self.assertEqual(result.independent_samples, 50003)
            self.assertEqual(result.normal_draws, 50003 * (4 if method == "score" else 3))

    def test_validation(self):
        for args in (dict(method="invalid"), dict(block_size=0), dict(block_size=True)):
            with self.assertRaises(ValueError):
                estimate_barrier_gamma(self.model, self.put, n_paths=8, seed=1, **args)
        for z in (np.zeros(4), np.zeros((7, 3)), np.full((6, 4), np.inf)):
            with self.assertRaises(ValueError):
                paired_observations(self.model, self.put, z)
