import math
import unittest
import numpy as np

from mcpricing.conditioning import remainder, smoothed_remainder
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston
from mcpricing.heston_paths import return_moments
from mcpricing.scaling import leading_terms, predicted_gains

MONTHLY = tuple(i/12 for i in range(1, 13))
CONTRACT = AsianPut(100., MONTHLY, 1.)
FANG = Heston(rate=0., v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)


def simulated_gains(spot, strike, means, sds, normals):
    logs = np.cumsum(means+sds*normals, axis=0)
    a, g = spot*np.exp(logs).mean(axis=0), spot*np.exp(logs.mean(axis=0))
    c = np.cov(np.maximum(strike-a, 0), np.maximum(strike-g, 0))
    return c[0, 0]/np.array([c[0, 0]-c[0, 1]**2/c[1, 1], remainder(strike, a, g).var(),
                             smoothed_remainder(spot, strike, means, sds, normals).var()])


class LeadingTermTests(unittest.TestCase):
    def test_each_average_against_simulation(self):
        # General weights, means and covariances: these are identities, not approximations.
        rng, n = np.random.default_rng(5), 400_000
        weights = np.array([.1, .2, .3, .4])
        root = .15*rng.standard_normal((2, 4, 4))
        covariance, mean = root @ root.swapaxes(1, 2), .1*rng.standard_normal((2, 4))-.02
        terms = leading_terms(mean, covariance, weights)
        for row in range(2):
            y = mean[row]+rng.standard_normal((n, 4)) @ root[row].T
            log_g = y @ weights
            g, below, v = np.exp(log_g), log_g < 0, (y-log_g[:, None])**2 @ weights
            # Y given log G = 0 is Y minus its regression on log G.
            with_g = covariance[row] @ weights
            variance = with_g @ weights
            shifted = y-np.outer(log_g, with_g/variance)
            d = (shifted**2 @ weights)/2
            f = math.exp(-.5*(mean[row] @ weights)**2/variance)/math.sqrt(2*math.pi*variance)
            samples = (below*(1-g), below*(1-g)**2, below*g*v/2, below*(1-g)*g*v/2, below*(g*v/2)**2,
                       f*d**2/2, f*d**3/3, (f*d**2/2)**2, v, log_g, log_g**2)
            for i, x in enumerate(samples):
                with self.subTest(row=row, term=i):
                    self.assertLess(abs(x.mean()-terms[i, row]), 4.5*x.std()/math.sqrt(n))


class PredictedGainTests(unittest.TestCase):
    def test_against_simulation(self):
        rng, n = np.random.default_rng(12), 2**18
        gaps = np.diff(MONTHLY, prepend=0.)[:, None]
        for model in (GBM(volatility=.2, rate=0.), GBM(volatility=.3, rate=.05, dividend=.01), FANG):
            normals = rng.standard_normal((12, n))
            if isinstance(model, GBM):
                drift = (model.rate-model.dividend-.5*model.volatility**2)*gaps
                means, sds = np.broadcast_to(drift, normals.shape), np.broadcast_to(model.volatility*np.sqrt(gaps), normals.shape)
            else:
                means, sds = (np.array(x)[:, 0] for x in zip(*return_moments(model, MONTHLY, (1,), n, rng, "exact")))
            prediction = predicted_gains(model, CONTRACT, n_paths=2**14)
            simulated = simulated_gains(model.spot, 100., means, sds, normals)
            for p, s, tolerance in zip(prediction.gains, simulated, (.15, .25, .15)):
                self.assertLess(abs(p/s-1), tolerance)

    def test_powers_of_the_ratio(self):
        a, b = (predicted_gains(GBM(volatility=s, rate=0.), CONTRACT) for s in (.0005, .001))
        self.assertAlmostEqual(a.ratio/b.ratio, 2, delta=.001)
        for x, y, power in zip(a.gains, b.gains, (2, 3, 4)):
            self.assertAlmostEqual(math.log(x/y, a.ratio/b.ratio), power, delta=2e-3)

    def test_heston_with_a_constant_variance_is_gbm(self):
        expected = predicted_gains(GBM(volatility=.2, rate=0.), CONTRACT)
        calm = lambda rho, n: predicted_gains(Heston(rate=0., v0=.04, kappa=1., theta=.04, xi=1e-3, rho=rho), CONTRACT, n_paths=n)
        for x, y in zip(calm(0., 256).gains, expected.gains):
            self.assertAlmostEqual(x/y, 1, delta=.01)
        # With correlation the variance paths carry part of the noise of log G. The control and the split
        # do not see how the noise is divided. Smoothing integrates over less of it, so it gains less.
        correlated = calm(-.8, 2**15)
        self.assertAlmostEqual(correlated.ratio/expected.ratio, 1, delta=.02)
        for i in (0, 1):
            self.assertLess(abs(correlated.gains[i]-expected.gains[i]), 4*correlated.standard_errors[i])
            self.assertLess(correlated.standard_errors[i], .05*expected.gains[i])
        self.assertLess(correlated.gains[2], .8*expected.gains[2])

    def test_refusals(self):
        # One fixing: the two puts are the same. Then forwards that differ by far more than the noise.
        for model, contract in ((GBM(), AsianPut(100., (1.,), 1.)),
                                (GBM(volatility=.01, rate=.2), AsianPut(170., tuple(5*t for t in MONTHLY), 5.))):
            with self.assertRaises(ValueError):
                predicted_gains(model, contract)


if __name__ == "__main__":
    unittest.main()
