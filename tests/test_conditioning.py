import math
import unittest
import numpy as np

from mcpricing.conditioning import (_check_moments, _joint_transforms, gbm_known_part, heston_known_part,
                                    predicted_gains, price_heston_asian, remainder, smoothed_remainder)
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston, _riccati, heston_geometric_put, log_geometric_transform
from mcpricing.heston_paths import return_moments
from mcpricing.workbench import _decode_asian, asian_cases

MONTHLY = tuple(i/12 for i in range(1, 13))
FANG = Heston(rate=0., v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)
ANDERSEN = Heston(rate=0., v0=.04, kappa=.5, theta=.04, xi=1., rho=-.9)
POSITIVE = Heston(rate=-.01, dividend=.03, v0=.02, kappa=3., theta=.09, xi=.8, rho=.4)
MODELS = (Heston(), FANG, ANDERSEN, POSITIVE)
# Deterministic prices from results/heston-reference-v1, cases A, B and C.
RECORDED = {Heston(): (.259024981, 3.970886534, 18.038395652), FANG: (.224265580, 3.368387966, 20.035456717),
            ANDERSEN: (.79235051, 3.28408619, 20.00147556)}


def gbm_averages(model, times, n, rng):
    gaps = np.diff(times, prepend=0.)
    x = np.cumsum((model.rate-model.dividend-.5*model.volatility**2)*gaps
                  + model.volatility*np.sqrt(gaps)*rng.standard_normal((n, len(gaps))), axis=1)
    return model.spot*np.exp(x).mean(axis=1), model.spot*np.exp(x.mean(axis=1))


class KnownPartTests(unittest.TestCase):
    def test_split_is_an_identity_on_every_path(self):
        a, g = gbm_averages(GBM(volatility=.6), MONTHLY, 20000, np.random.default_rng(1))
        self.assertGreater(np.count_nonzero(remainder(100., a, g)), 100)
        np.testing.assert_allclose((100-a)*(g < 100)+remainder(100., a, g), np.maximum(100-a, 0), atol=1e-12)

    def test_gbm_split_reaches_the_reference(self):
        rng = np.random.default_rng(2)
        for case in asian_cases():
            model, contract = _decode_asian(case)
            known, price = gbm_known_part(model, contract), asian_put_reference(model, contract).price
            with self.subTest(case["case_id"]):
                if len(contract.fixing_times) == 1:                    # G = A: nothing is left over
                    self.assertAlmostEqual(known, price, delta=1e-12)
                    continue
                values = np.concatenate([remainder(contract.strike, *gbm_averages(model, contract.fixing_times, 20000, rng))
                                         for _ in range(10)])*math.exp(-model.rate*contract.maturity)
                error = values.std(ddof=1)/math.sqrt(len(values))
                self.assertLess(error, .03*price)
                self.assertLess(abs(known+values.mean()-price)/error, 4)

    def test_heston_one_fixing_is_the_european_put(self):
        for model in MODELS:                                           # both signs of rho: both contours
            contract = AsianPut(105., (1.,), 1.)
            self.assertAlmostEqual(heston_known_part(model, contract), heston_geometric_put(model, contract).price, delta=1e-11)

    def test_heston_limit_of_constant_variance(self):
        contract = AsianPut(100., MONTHLY, 1.)
        exact = gbm_known_part(GBM(), contract)
        gap = [heston_known_part(Heston(kappa=1., xi=xi, rho=0.), contract)-exact for xi in (.02, .01)]
        self.assertLess(abs(gap[1]), 2e-4)
        self.assertAlmostEqual(gap[0]/gap[1], 4, delta=.02)

    def test_heston_known_part_is_a_close_lower_bound(self):
        for model, prices in RECORDED.items():
            for strike, price in zip((80., 100., 120.), prices):
                gap = price-heston_known_part(model, AsianPut(strike, MONTHLY, 1.))
                with self.subTest(model=model, strike=strike):
                    self.assertTrue(0 < gap < 3e-3, gap)

    def test_joint_transforms(self):
        z = np.array([0, 1, .5+3j, .5+40j])
        for model in MODELS:
            plain, stocks = _joint_transforms(model, np.array(MONTHLY), z)
            np.testing.assert_allclose(plain, log_geometric_transform(model, MONTHLY, z), rtol=1e-13)
            forward = np.mean(np.exp((model.rate-model.dividend)*np.array(MONTHLY)))
            self.assertAlmostEqual(stocks[0].real, forward, delta=1e-13)

    def test_default_tolerance_is_tight_enough(self):
        for model in MODELS:
            for strike in (60., 95., 150.):
                contract = AsianPut(strike, MONTHLY, 1.)
                with self.subTest(model=model, strike=strike):
                    self.assertAlmostEqual(heston_known_part(model, contract),
                                           heston_known_part(model, contract, tolerance=1e-14), delta=1e-11)

    def test_infinite_moments_are_refused(self):
        # One interval, a = c + 1: integrate D' = xi^2 D^2/2 - beta D + (a^2-a)/2 up to its explosion.
        # 2 kappa theta / xi^2 is the integer 1, so the phase of the closed form would not show it.
        model, a = Heston(kappa=.5, theta=.36, xi=.6, rho=0.), 1.5
        steps, D, t = 1e-4, 0., 0.
        while D < 1e4:
            slope = lambda y: .5*model.xi**2*y*y-model.kappa*y+.5*(a*a-a)
            step = steps/(1+D)
            D, t = D+step*slope(D+.5*step*slope(D)), t+step
        for factor in (.99, .5):
            _check_moments(model, np.array([factor*t]), .5)
        for factor in (1.01, 2., 7.):
            with self.assertRaises(ArithmeticError):
                heston_known_part(model, AsianPut(100., (factor*t,), factor*t))


def conditional_law(model, times, n, rng, scheme="exact", steps=1):
    return [np.array(x)[:, 0] for x in zip(*return_moments(model, times, (steps,), n, rng, scheme))]


class PredictedGainTests(unittest.TestCase):
    def test_against_simulation(self):
        rng, gaps = np.random.default_rng(12), np.diff(MONTHLY, prepend=0.)[:, None]
        for volatility, strike in ((.1, 100.), (.2, 110.), (.4, 100.)):
            model, contract = GBM(volatility=volatility), AsianPut(strike, MONTHLY, 1.)
            means = np.broadcast_to((model.rate-.5*volatility**2)*gaps, (len(gaps), 200000))
            sds = np.broadcast_to(volatility*np.sqrt(gaps), means.shape)
            normals = rng.standard_normal(means.shape)
            logs = np.cumsum(means+sds*normals, axis=0)
            a, g = 100*np.exp(logs).mean(axis=0), 100*np.exp(logs.mean(axis=0))
            c = np.cov(np.maximum(strike-a, 0), np.maximum(strike-g, 0))
            left = (c[0, 0]-c[0, 1]**2/c[1, 1], remainder(strike, a, g).var(),
                    smoothed_remainder(100., strike, means, sds, normals).var())
            for predicted, variance, tolerance in zip(predicted_gains(model, contract), left, (.12, .25, .12)):
                self.assertAlmostEqual(predicted*variance/c[0, 0], 1, delta=tolerance)

    def test_orders(self):
        gain = lambda s: np.array(predicted_gains(GBM(volatility=s, rate=0.), AsianPut(100., MONTHLY, 1.)))
        np.testing.assert_allclose(np.log2(gain(.0005)/gain(.001)), (2, 3, 4), atol=2e-3)
        with self.assertRaises(ValueError):
            predicted_gains(GBM(), AsianPut(100., (1.,), 1.))


class SmoothedRemainderTests(unittest.TestCase):
    def test_against_brute_force_integration(self):
        # Move each path along the direction of log G and integrate the raw remainder.
        # It jumps to zero where G = K, so the grid ends exactly there. The kink at A = K
        # costs the trapezoidal rule up to slope * step^2 / 8, about 1e-7.
        rng = np.random.default_rng(4)
        for model, strike in ((FANG, 100.), (ANDERSEN, 90.), (POSITIVE, 110.)):
            means, sds = conditional_law(model, MONTHLY, 40, rng)
            normals = rng.standard_normal(means.shape)
            u = np.arange(12, 0, -1)[:, None]*sds
            u /= np.sqrt(np.sum(u*u, axis=0))
            across = normals-u*np.sum(u*normals, axis=0)
            brute = []
            for i in range(40):
                logs = lambda x: np.cumsum(means[:, i]+sds[:, i]*(across[:, i]+np.multiply.outer(x, u[:, i])), axis=1)
                start, end = logs(np.array([0., 1.])).mean(axis=1)            # log(G / S_0) is linear in x
                edge = (math.log(strike/100)-start)/(end-start)
                x = np.linspace(edge-3, edge, 20001)
                a, g = 100*np.exp(logs(x)).mean(axis=1), 100*np.exp(logs(x).mean(axis=1))
                self.assertEqual(remainder(strike, a, g)[0], 0)                # the band lies inside the grid
                y = np.maximum(a-strike, 0)*np.exp(-.5*x*x)
                brute.append((y.sum()-.5*y[-1])*(x[1]-x[0])/math.sqrt(2*math.pi))
            with self.subTest(model=model):
                self.assertGreater(max(brute), 1e-4)
                np.testing.assert_allclose(smoothed_remainder(100., strike, means, sds, normals), brute,
                                           rtol=1e-5, atol=2e-7)

    def test_does_not_depend_on_the_integrated_direction(self):
        rng = np.random.default_rng(5)
        means, sds = conditional_law(FANG, MONTHLY, 500, rng)
        normals = rng.standard_normal(means.shape)
        moved = normals+3*np.arange(12, 0, -1)[:, None]*sds
        first, second = (smoothed_remainder(100., 100., means, sds, z) for z in (normals, moved))
        np.testing.assert_allclose(first, second, rtol=1e-6, atol=1e-12)

    def test_gbm_against_the_reference(self):
        # Under GBM nothing is conditioned on: the moments are the same on every path.
        model, contract, rng = GBM(volatility=.4), AsianPut(95., MONTHLY, 1.), np.random.default_rng(6)
        ones = np.ones((12, 20000))
        values = smoothed_remainder(100., 95., (.03-.08)/12*ones, .4/math.sqrt(12)*ones, rng.standard_normal(ones.shape))
        values *= math.exp(-.03)
        error = values.std(ddof=1)/math.sqrt(values.size)
        gap = gbm_known_part(model, contract)+values.mean()-asian_put_reference(model, contract).price
        self.assertLess(error, 2e-4)
        self.assertLess(abs(gap)/error, 4)

    def test_paths_without_variance(self):
        zeros, z = np.zeros((3, 2)), np.ones((3, 2))
        means = np.array([[-.2, .2], [.3, .1], [.1, 0.]])
        logs = np.cumsum(means, axis=0)
        expected = remainder(103., 100*np.exp(logs).mean(axis=0), 100*np.exp(logs.mean(axis=0)))
        np.testing.assert_allclose(smoothed_remainder(100., 103., means, zeros, z), expected)

    def test_heston_estimates_against_the_recorded_prices(self):
        for model, prices in RECORDED.items():
            contract = AsianPut(100., MONTHLY, 1.)
            for smooth, largest in ((True, 5e-5), (False, 3e-4)):
                result = price_heston_asian(model, contract, n_paths=20000, seed=8, smooth=smooth)
                with self.subTest(model=model, smooth=smooth):
                    self.assertLess(result.standard_error, largest)
                    self.assertLess(abs(result.price-prices[1])/result.standard_error, 4)

    def test_other_schemes_and_validation(self):
        contract = AsianPut(100., MONTHLY, 1.)
        for scheme, steps in (("qe", 4), ("euler", 16)):
            result = price_heston_asian(FANG, contract, n_paths=20000, seed=9, steps=steps, scheme=scheme)
            self.assertLess(abs(result.price-RECORDED[FANG][1]), 4*result.standard_error+5e-5)
        with self.assertRaises(ValueError):
            price_heston_asian(FANG, contract, n_paths=1, seed=1)


if __name__ == "__main__":    unittest.main()
