import math
import unittest
import numpy as np

from mcpricing.asian import geometric_put as asian_geometric_put
from mcpricing.basket_reference import equal_correlation_put, two_asset_put
from mcpricing.conditioning import gbm_known_part, remainder, smoothed_remainder as asian_smoothed_remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.lognormal_average import (LognormalAverage, _band, _edge, _integral, basket, geometric_put, known_part,
                                         levelled, predicted_gains, price_put, smoothed_remainder)
from mcpricing.scaling import predicted_gains as asian_predicted_gains

MONTHLY = tuple(i/12 for i in range(1, 13))
# The second price falls when the average rises: loadings 0.57 and -0.44.
HEDGED = basket(100., (.7, .3), .6, [[1, -.9], [-.9, 1]], (1.,))


def equal(n, correlation, volatility, times=(1.,), **options):
    return basket(100., np.full(n, 1/n), volatility, correlation+(1-correlation)*np.eye(n), times, **options)


class AsianCaseTests(unittest.TestCase):
    """One stock and several dates must give conditioning.py and scaling.py back."""

    def test_every_part(self):
        for times, vol, strike in ((MONTHLY, .2, 100.), ((.1, .5, 2.), .4, 90.)):
            model, contract = GBM(rate=.05, dividend=.01, volatility=vol), AsianPut(strike, times, times[-1])
            average = basket(100., 1., vol, 1., times, rate=.05, dividends=.01)
            gaps = np.diff(times, prepend=0.)[:, None]
            normals = np.random.default_rng(1).standard_normal((len(times), 5000))
            means, sds = np.broadcast_to((.04-.5*vol**2)*gaps, normals.shape), np.broadcast_to(vol*np.sqrt(gaps), normals.shape)
            with self.subTest(vol=vol):
                self.assertAlmostEqual(known_part(average, strike), gbm_known_part(model, contract), delta=1e-12)
                self.assertAlmostEqual(geometric_put(average, strike), asian_geometric_put(model, contract), delta=1e-12)
                np.testing.assert_allclose(average.logs(normals), math.log(100)+np.cumsum(means+sds*normals, axis=0), rtol=1e-13)
                np.testing.assert_allclose(smoothed_remainder(average, strike, average.logs(normals)),
                                           asian_smoothed_remainder(100., strike, means, sds, normals), rtol=1e-9, atol=1e-12)
                np.testing.assert_allclose(predicted_gains(average, strike).gains, asian_predicted_gains(model, contract).gains, rtol=1e-9)


class NegativeLoadingTests(unittest.TestCase):
    def test_a_single_interval_gives_the_wrong_price(self):
        exact = two_asset_put(100., HEDGED.mean, HEDGED.covariance, HEDGED.weights)
        logs = HEDGED.logs(np.random.default_rng(2).standard_normal((2, 50000)))
        alpha, beta, lower, _, _, upper = _band(HEDGED, 100., logs)
        self.assertLess(beta.min(), -.4)
        single = _integral(alpha, beta, _edge(alpha, beta, upper, lower), np.full(logs.shape[1], upper))
        z = {}
        for name, values in (("one interval", 100*single), ("smoothed", smoothed_remainder(HEDGED, 100., logs)),
                             ("split", remainder(100., *HEDGED.averages(logs)))):
            gap = known_part(HEDGED, 100.)+values.mean()-exact
            z[name] = gap/(values.std()/math.sqrt(values.size))
            if name == "one interval":
                self.assertLess(gap, -.3)                                # the price is 12.16
        self.assertLess(z["one interval"], -20)
        self.assertLess(max(abs(z["smoothed"]), abs(z["split"])), 4)

    def test_paths_against_brute_force_integration(self):
        # The trapezoidal rule ends at x_G, where the remainder jumps. Its kinks at A = K cost about step^2.
        logs = HEDGED.logs(np.random.default_rng(3).standard_normal((2, 300)))
        for strike in (70., 100., 130.):
            top = (math.log(strike)-HEDGED.centre)/HEDGED.sd
            x, step = np.linspace(-12, top, 40001, retstep=True)
            along = HEDGED.loadings[:, None]
            rest = logs-along*(HEDGED.weights @ logs-HEDGED.centre)/HEDGED.sd
            brute = []
            for path in rest.T:
                y = np.maximum(HEDGED.weights @ np.exp(path[:, None]+along*x)-strike, 0)*np.exp(-.5*x*x)
                brute.append(step*(y.sum()-.5*(y[0]+y[-1]))/math.sqrt(2*math.pi))
            _, _, lower, left, right, _ = _band(HEDGED, strike, logs)
            with self.subTest(strike=strike):
                self.assertTrue(np.any(left < right) and np.any(left > lower))
                self.assertEqual(np.any(left == right), strike < 130)     # some paths never fall below the strike
                np.testing.assert_allclose(smoothed_remainder(HEDGED, strike, logs), brute, rtol=1e-6, atol=2e-6)

    def test_a_loading_of_zero(self):
        # b_2 = 0: the second price alone can keep A above the strike, with no zero to find.
        average = basket(100., (.5, .5), (.6, .3), [[1, -.5], [-.5, 1]], (1.,))
        self.assertLess(abs(average.loadings[1]), 1e-12)
        exact = two_asset_put(70., average.mean, average.covariance, average.weights)
        result = price_put(average, 70., n_paths=50000, seed=4)
        self.assertLess(abs(result.price-exact), 4*result.standard_error)


class ReferenceTests(unittest.TestCase):
    def test_two_routes_and_refinement(self):
        for correlation in (0, .3, .99):
            for vol in (.1, .4):
                for strike in (90., 110.):
                    average = equal(2, correlation, vol)
                    law = average.mean, average.covariance, average.weights
                    a, b = equal_correlation_put(strike, 2, vol, correlation), two_asset_put(strike, *law)
                    with self.subTest(correlation=correlation, vol=vol, strike=strike):
                        self.assertAlmostEqual(a, b, delta=1e-11)
                        self.assertAlmostEqual(b, two_asset_put(strike, *law, panels=100, order=24, width=12.), delta=1e-12)
        for n in (5, 30):
            for correlation in (0, .9):
                a, b = (equal_correlation_put(100., n, .4, correlation, **options) for options in ({}, dict(points_per_sd=37, width=11.)))
                self.assertAlmostEqual(a, b, delta=1e-11)

    def test_against_quantlib(self):
        try:
            import QuantLib as ql
        except ImportError:
            self.skipTest("QuantLib is not installed.")
        today = ql.Date(1, 1, 2025)
        ql.Settings.instance().evaluationDate = today
        count = ql.Actual365Fixed()
        flat = ql.YieldTermStructureHandle(ql.FlatForward(today, 0., count))

        def choi(average, strike, vols, correlation, points):
            """Choi's (2018) quadrature engine: deterministic, exact in the limit of many points."""
            process = [ql.BlackScholesMertonProcess(ql.QuoteHandle(ql.SimpleQuote(100.)), flat, flat,
                       ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), v, count))) for v in vols]
            matrix = ql.Matrix([[float(x) for x in row] for row in correlation])
            option = ql.BasketOption(ql.AverageBasketPayoff(ql.PlainVanillaPayoff(ql.Option.Put, strike), ql.Array(list(average.weights))),
                                     ql.EuropeanExercise(today+365))
            option.setPricingEngine(ql.ChoiBasketEngine(ql.GeneralizedBlackScholesProcessVector(process), matrix, points))
            return option.NPV()

        self.assertAlmostEqual(choi(equal(5, .9, .2), 100., (.2,)*5, .9+.1*np.eye(5), 20.),
                               equal_correlation_put(100., 5, .2, .9), delta=1e-8)
        # With a negative loading the engine converges slowly, towards the reference.
        exact = two_asset_put(100., HEDGED.mean, HEDGED.covariance, HEDGED.weights)
        gaps = [abs(choi(HEDGED, 100., (.6, .6), [[1, -.9], [-.9, 1]], x)-exact) for x in (20., 80.)]
        self.assertLess(gaps[0], 3e-3)
        self.assertLess(gaps[1], 2e-4)


class EstimatorTests(unittest.TestCase):
    def test_equal_correlations_against_the_reference(self):
        for n, correlation, vol, strike in ((2, .6, .4, 90.), (5, .3, .2, 100.), (30, .9, .2, 110.), (30, 0, .4, 100.)):
            exact = equal_correlation_put(strike, n, vol, correlation)
            for smooth in (True, False):
                result = price_put(equal(n, correlation, vol), strike, n_paths=20000, seed=5, smooth=smooth)
                with self.subTest(n=n, correlation=correlation, smooth=smooth):
                    self.assertLess(abs(result.price-exact), 4*result.standard_error)

    def test_asian_basket_with_nearly_equal_stocks_is_an_asian_option(self):
        # Correlation 1 - 1e-12: the two stocks differ by about 1e-7, and the put by far less than the error.
        model, contract = GBM(volatility=.3), AsianPut(105., MONTHLY, 1.)
        average = basket(100., (.4, .6), .3, [[1, 1-1e-12], [1-1e-12, 1]], MONTHLY, rate=.03)
        result = price_put(average, 105., n_paths=20000, seed=6)
        self.assertLess(result.standard_error, 1e-4)
        self.assertLess(abs(result.price-asian_put_reference(model, contract).price), 4*result.standard_error)

    def test_levelled_weights(self):
        average = basket((60., 140.), (.5, .5), .2, [[1, .95], [.95, 1]], (1.,))
        level = levelled(average)
        np.testing.assert_allclose(level.forwards, 100, rtol=1e-12)
        logs = np.random.default_rng(7).standard_normal((2, 20000))
        a, b = average.averages(average.logs(logs)), level.averages(level.logs(logs))
        np.testing.assert_allclose(a[0], b[0], rtol=1e-12)                # the same A, two different G below it
        self.assertTrue(np.all(b[1] <= b[0]*(1+1e-14)))
        exact = two_asset_put(100., average.mean, average.covariance, average.weights)
        errors = []
        for x in (average, level):
            result = price_put(x, 100., n_paths=20000, seed=8)
            self.assertLess(abs(result.price-exact), 4*result.standard_error)
            errors.append(result.standard_error)
        self.assertGreater(errors[0]/errors[1], 10)

    def test_validation(self):
        with self.assertRaises(ValueError):
            LognormalAverage([0, 0], np.eye(2), [.5, .6])
        with self.assertRaises(ValueError):
            LognormalAverage([0, 0], np.eye(3), [.5, .5])
        with self.assertRaises(np.linalg.LinAlgError):
            equal(2, 1., .2).root


class PredictionTests(unittest.TestCase):
    def test_closed_form_constants(self):
        # docs/notes/baskets.md, section 3: at the money, small volatility, c2 = 2 / (n - 1).
        c0, density = .5-.5/math.pi, 1/math.sqrt(2*math.pi)
        for n in (2, 5, 30):
            c2, p = 2/(n-1), predicted_gains(equal(n, .9, 1e-4), 100.)
            constants = (4*c0/(.5*(1+c2)-.25-density**2/4/c0), 24*c0/density/((1+c2)*(1+2*c2)),
                         64*c0/density**2/(2*c2*(1+c2)*(2+3*c2)))
            for gain, constant, power in zip(p.gains, constants, (2, 3, 4)):
                self.assertAlmostEqual(gain/p.ratio**power/constant, 1, delta=2e-3)

    def test_against_simulation(self):
        average, n = equal(30, .9, .2), 2**16
        logs = average.logs(np.random.default_rng(9).standard_normal((30, n)))
        a, g = average.averages(logs)
        c = np.cov(np.maximum(100-a, 0), np.maximum(100-g, 0))
        noise = c[0, 0]-c[0, 1]**2/c[1, 1], remainder(100., a, g).var(), smoothed_remainder(average, 100., logs).var()
        for p, s, tolerance in zip(predicted_gains(average, 100.).gains, c[0, 0]/np.array(noise), (.1, .25, .1)):
            self.assertLess(abs(p/s-1), tolerance)


if __name__ == "__main__":
    unittest.main()
