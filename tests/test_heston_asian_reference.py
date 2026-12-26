import math
import unittest
import numpy as np

try:
    from scipy.special import roots_jacobi
except ImportError:
    roots_jacobi = None

from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston, _riccati, heston_geometric_put
from mcpricing.heston_asian_reference import _partial_transform, heston_asian_put_references

MONTHLY = tuple(i/12 for i in range(1, 13))


@unittest.skipIf(roots_jacobi is None, "SciPy is not installed")
class HestonAsianReferenceTests(unittest.TestCase):
    def test_partial_transform_integrates_to_the_affine_transform(self):
        """Summing over the end variance must recover E[exp(z X)], which comes
        from an ordinary differential equation and not from Bessel functions."""
        z = np.array([0, 1, .5+3j, 50j, .5+400j])
        start = np.array([0., 1e-4, .0175, .2])
        for model, tau in ((Heston(), 1/12), (Heston(rate=-.01, dividend=.03, v0=.02, kappa=3., theta=.09, xi=.8, rho=.4), .5),
                           (Heston(rate=0., v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711), 1/12)):
            power = 2*model.feller_ratio-1
            top = max(model.v0, model.theta)+16*model.xi**2/model.kappa
            nodes, weights = roots_jacobi(64, 0, power)
            half = .5*math.sqrt(top)
            psi = _partial_transform(model, z, start, (half*(nodes+1))**2, tau)
            total = psi @ (2*weights*half**(power+1))
            A, D = _riccati(model, z, np.zeros_like(z), tau)
            np.testing.assert_allclose(total, np.exp(A[:, None]+D[:, None]*start), atol=1e-8)

    def test_does_not_depend_on_the_settings(self):
        runs = [heston_asian_put_references(Heston(), MONTHLY, (80., 100., 120.), **settings) for settings in (
            dict(half_range=2.5, frequency=200., variance_nodes=40),
            dict(half_range=3.1, frequency=600., variance_nodes=48, variance_max=1.))]
        np.testing.assert_allclose(runs[0].prices, runs[1].prices, atol=2e-9)
        self.assertLess(runs[1].mass_error, 1e-11)
        self.assertLess(runs[1].forward_error, 1e-11)

    def test_delta_and_gamma_are_the_derivatives_of_the_price(self):
        """P(S, K) scales with (S, K) together, so one run at five strikes gives five spots."""
        h, strike, settings = .01, 103., dict(half_range=2.5, frequency=300.)
        moves = np.exp(h*np.array([-2, -1, 0, 1, 2]))
        run = heston_asian_put_references(Heston(), (.25, .5, 1.), tuple(strike/moves), **settings)
        p = np.array(run.prices)*moves
        first, second = np.array([1, -8, 0, 8, -1]) @ p/(12*h), np.array([-1, 16, -30, 16, -1]) @ p/(12*h*h)
        self.assertAlmostEqual(run.deltas[2], first/100, delta=1e-5)
        self.assertAlmostEqual(run.gammas[2], (second-first)/100**2, delta=1e-6)

    def test_two_fixings_against_simulation_free_bounds_and_order(self):
        """The arithmetic put is below the geometric put, and convex and
        increasing in the strike."""
        strikes = (90., 95., 100., 105., 110.)
        prices = heston_asian_put_references(Heston(), (.5, 1.), strikes, half_range=2.5, frequency=300.).prices
        for strike, price in zip(strikes, prices):
            self.assertLess(price, heston_geometric_put(Heston(), AsianPut(strike, (.5, 1.), 1.)).price)
        self.assertTrue(np.all(np.diff(prices) > 0))
        self.assertTrue(np.all(np.diff(prices, 2) > 0))

    def test_black_scholes_limit(self):
        """With v0 = theta and rho = 0 the gap to GBM falls like xi^2."""
        times = (.25, .5, .75, 1.)
        exact = asian_put_reference(GBM(), AsianPut(100., times, 1.)).price
        gaps = []
        for xi in (.1, .05):
            model = Heston(kappa=1., xi=xi, rho=0.)
            result = heston_asian_put_references(model, times, (100.,), half_range=2., frequency=250., variance_nodes=96)
            gaps.append(result.prices[0]-exact)
        self.assertLess(abs(gaps[1]), 5e-3)
        self.assertAlmostEqual(gaps[0]/gaps[1], 4, delta=.1)

    def test_the_default_range_holds_a_nearly_normal_variance(self):
        """With 2 kappa theta / xi^2 = 100 the spread of the variance about its
        mean, and not its exponential tail, decides how far the nodes must reach."""
        model = Heston(kappa=5., xi=math.sqrt(.004))
        self.assertAlmostEqual(model.feller_ratio, 100)
        settings = dict(half_range=2., frequency=250.)
        default = heston_asian_put_references(model, (.5, 1.), (100.,), **settings)
        wide = heston_asian_put_references(model, (.5, 1.), (100.,), variance_max=.25, variance_nodes=96, **settings)
        self.assertAlmostEqual(default.prices[0], wide.prices[0], delta=1e-8)

    def test_lost_probability_is_refused(self):
        with self.assertRaisesRegex(ArithmeticError, "total probability"):
            heston_asian_put_references(Heston(), (1/365, 2/365, 3/365), (100.,), half_range=2., frequency=400.)

    def test_one_fixing_is_rejected(self):
        with self.assertRaises(ValueError):
            heston_asian_put_references(Heston(), (1.,), (100.,))


if __name__ == "__main__":
    unittest.main()
