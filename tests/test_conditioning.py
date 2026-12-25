import math
import unittest
import numpy as np

from mcpricing.conditioning import _check_moments, _joint_transforms, gbm_known_part, heston_known_part, remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston, _riccati, heston_geometric_put, log_geometric_transform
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

    def test_step_is_fine_enough(self):
        for model in MODELS:
            contract = AsianPut(95., MONTHLY, 1.)
            self.assertAlmostEqual(heston_known_part(model, contract),
                                   heston_known_part(model, contract, h=.05, tail=1e-17), delta=1e-11)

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


if __name__ == "__main__":
    unittest.main()
