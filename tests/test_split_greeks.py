from dataclasses import replace
import math
import unittest
import numpy as np

from mcpricing.conditioning import gbm_known_part, heston_known_part, price_heston_asian, smoothed_remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston
from mcpricing.heston_paths import return_moments
from mcpricing.split_greeks import _gbm_known, _heston_known, price_with_greeks, remainder_derivatives, scale_moments, scaled

MONTHLY = tuple(i/12 for i in range(1, 13))
CONTRACT = AsianPut(105., MONTHLY, 1.)
CALM = GBM(volatility=.3, rate=.05, dividend=.01)
FANG = Heston(rate=.03, dividend=.01, v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)


def moved(model, u=0., e=0.):
    return replace(scaled(model, math.exp(e)), spot=model.spot*math.exp(u))


def differences(f, h):
    """Central differences of f(u, e): d/du, d2/du2 and d/de at zero, of fourth order."""
    first = lambda g: (8*(g(h)-g(-h))-(g(2*h)-g(-2*h)))/(12*h)
    along = lambda u: f(u, 0.)
    second = (16*(along(h)+along(-h))-(along(2*h)+along(-2*h))-30*along(0.))/(12*h*h)
    return np.array([first(along), second, first(lambda e: f(0., e))])


class RemainderTests(unittest.TestCase):
    def test_path_by_path_against_differences(self):
        rng, n = np.random.default_rng(1), 500
        gaps, z = np.diff(MONTHLY, prepend=0.), rng.standard_normal((12, n))
        carry = ((CALM.rate-CALM.dividend)*gaps)[:, None]
        for rho, drawn in ((0., np.ones((12, n))), (-.6, rng.gamma(2., .5, (12, n)))):
            area = .09*gaps[:, None]*drawn
            explained = 0. if rho == 0 else rho*np.sqrt(area)*rng.standard_normal((12, n))    # J: any numbers will do
            moments = lambda e: (carry+math.exp(e)*explained-math.exp(2*e)*area/2, math.exp(e)*np.sqrt((1-rho**2)*area))
            model = CALM if rho == 0 else replace(FANG, rate=CALM.rate, dividend=CALM.dividend, rho=rho)
            got = remainder_derivatives(100., 105., *moments(0.), z, *scale_moments(model, gaps, *moments(0.)))
            f = lambda u, e: smoothed_remainder(100.*math.exp(u), 105., *moments(e), z, tolerance=1e-9)
            np.testing.assert_allclose(got[0], f(0., 0.), rtol=1e-9, atol=1e-13)
            for row, expected in zip(got[1:], differences(f, 2e-3)):
                np.testing.assert_allclose(row, expected, atol=2e-6*np.abs(expected).max())

    def test_a_change_of_one_interval_only(self):
        # The direction of log G then turns, so paths differ but their mean does not. Two fixings:
        # integrate over both normals on a grid.
        x, w = np.polynomial.hermite_e.hermegauss(60)
        z, w = np.array([a.ravel() for a in np.meshgrid(x, x)]), np.outer(w, w).ravel()/(2*math.pi)
        ones = np.ones(z.shape[1])
        moments = lambda h: (np.outer([.01+.3*h, -.02], ones), np.outer([.2+h, .3], ones))
        value = lambda h: w @ smoothed_remainder(100., 103., *moments(h), z)
        got = w @ remainder_derivatives(100., 103., *moments(0.), z, np.outer([.3, 0], ones), np.outer([1., 0], ones))[3]
        h = 1e-3
        self.assertAlmostEqual(got, (8*(value(h)-value(-h))-(value(2*h)-value(-2*h)))/(12*h), delta=1e-7*abs(got))


class MeanTests(unittest.TestCase):
    def test_the_mean_equals_the_reference_without_random_numbers(self):
        """With three fixings the expectation is a smooth integral over three normals, so Hermite nodes
        in their place give the mean of the estimator itself, free of sampling error."""
        x, w = np.polynomial.hermite_e.hermegauss(30)
        z = np.array([a.ravel() for a in np.meshgrid(x, x, x)])
        w = np.multiply.outer(np.multiply.outer(w, w), w).ravel()/(2*math.pi)**1.5
        for strike, model, times in ((90., GBM(), (.25, .5, 1.)), (105., replace(CALM, volatility=.35), (.1, .7, 1.2))):
            contract, gaps = AsianPut(strike, times, times[-1]), np.diff(times, prepend=0.)[:, None]
            means = np.broadcast_to((model.rate-model.dividend-.5*model.volatility**2)*gaps, z.shape)
            sds = np.broadcast_to(model.volatility*np.sqrt(gaps), z.shape)
            rest = remainder_derivatives(100., strike, means, sds, z, *scale_moments(model, gaps[:, 0], means, sds)) @ w
            value, first, second, scale = _gbm_known(model, contract)+math.exp(-model.rate*times[-1])*rest
            r = asian_put_reference(model, contract)
            np.testing.assert_allclose([value, first/100., (second-first)/100.**2, scale],
                                       [r.price, r.delta, r.gamma, model.volatility*r.vega], rtol=1e-12)


class KnownPartTests(unittest.TestCase):
    def test_against_differences(self):
        for model, function, exact in ((CALM, _gbm_known, gbm_known_part), (FANG, _heston_known, heston_known_part),
                                       (replace(FANG, rho=.4), _heston_known, heston_known_part)):
            options = {} if model is CALM else dict(tolerance=1e-11)
            f = lambda u, e: exact(moved(model, u, e), CONTRACT, **options)
            got = function(model, CONTRACT)
            self.assertAlmostEqual(got[0], f(0., 0.), delta=1e-9)
            np.testing.assert_allclose(got[1:], differences(f, 2e-3), rtol=1e-6)


class EstimateTests(unittest.TestCase):
    def test_gbm_against_the_deterministic_price(self):
        exact = asian_put_reference(CALM, CONTRACT)
        got = price_with_greeks(CALM, CONTRACT, n_paths=2**15, seed=3)
        for value, error, expected in zip((got.price, got.delta, got.gamma, got.vega), got.standard_errors,
                                          (exact.price, exact.delta, exact.gamma, exact.vega*CALM.volatility)):
            self.assertLess(abs(value-expected), 4*error)
            self.assertLess(error, 2e-3*abs(expected))

    def test_heston_against_differences_on_common_random_numbers(self):
        # Scaling the volatility leaves the noncentral chi-square draws unchanged up to the same factor.
        f = lambda u, e: price_heston_asian(moved(FANG, u, e), CONTRACT, n_paths=4096, seed=8).price
        got, spot = price_with_greeks(FANG, CONTRACT, n_paths=4096, seed=8), FANG.spot
        first, second, vega = differences(f, 5e-3)
        self.assertAlmostEqual(got.price, f(0., 0.), delta=1e-10)
        for value, expected in zip((got.delta, got.gamma, got.vega), (first/spot, (second-first)/spot**2, vega)):
            self.assertAlmostEqual(value/expected, 1, delta=1e-5)

    def test_what_the_geometric_control_leaves_of_delta(self):
        # The paths with G < K < A, on which only one of the two payoffs has its derivative, carry the noise.
        rng, n = np.random.default_rng(4), 2**17
        means, sds = (np.array(x)[:, 0] for x in zip(*return_moments(FANG, MONTHLY, (1,), n, rng, "exact")))
        logs = np.cumsum(means+sds*rng.standard_normal(means.shape), axis=0)
        for strike in (90., 100.):
            a, g = 100*np.exp(logs).mean(axis=0), 100*np.exp(logs.mean(axis=0))
            c = np.cov((a < strike)*a, (g < strike)*g)
            left, band = c[0, 0]-c[0, 1]**2/c[1, 1], np.mean((g < strike) & (strike < a))
            self.assertAlmostEqual(left/(strike**2*band), 1, delta=.05)

    def test_perfect_correlation_is_refused(self):
        with self.assertRaises(ValueError):
            price_with_greeks(replace(FANG, rho=-1.), CONTRACT, n_paths=16, seed=1)


if __name__ == "__main__":
    unittest.main()
