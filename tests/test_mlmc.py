import math
import unittest
import numpy as np

from mcpricing.asian import geometric_put
from mcpricing.gbm import GBM, AsianPut
from mcpricing.mlmc import (LevelStatistics, consistency, fit_rate, level_rates, level_statistics, make_plan,
                            remaining_bias, run_plan)

MODEL, CONTRACT = GBM(volatility=.3), AsianPut(100., (1.,), 1.)
EXACT = geometric_put(MODEL, CONTRACT)                 # one fixing: the Black-Scholes put


def gbm_sampler(milstein, first_steps=2):
    """European put with S stepped by Euler or Milstein; the coarse path uses summed increments."""
    r, s = MODEL.rate, MODEL.volatility

    def step(x, h, dw):
        x_next = x*(1+r*h+s*dw)
        return x_next+0.5*s*s*x*(dw*dw-h) if milstein else x_next

    def sample(level, n, rng):
        steps = first_steps*2**level
        h, fine, coarse = 1/steps, np.full(n, MODEL.spot), np.full(n, MODEL.spot)
        for _ in range(steps//2):
            a, b = math.sqrt(h)*rng.standard_normal((2, n))
            fine = step(step(fine, h, a), h, b)
            coarse = step(coarse, 2*h, a+b)
        payoff = lambda x: CONTRACT.payoff(MODEL, x)
        return payoff(fine), payoff(coarse) if level else np.zeros(n)
    return sample


def costs(levels, first_steps=2):
    return [first_steps*2**l*(1.5 if l else 1) for l in range(levels)]


def pilot(sampler, levels, n, seed):
    rng = np.random.default_rng(seed)
    return [level_statistics(sampler, l, c, n, rng) for l, c in enumerate(costs(levels))]


def artificial(means, variances, samples=10**6):
    one = lambda x: np.array([float(x)])
    return [LevelStatistics(l, samples, 2.**l, one(m), one(v), one(3), one(0), one(4), one(0), one(4))
            for l, (m, v) in enumerate(zip(means, variances))]


class MultilevelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.euler, cls.milstein = (pilot(gbm_sampler(m), 6, 60000, 11+m) for m in (False, True))

    def test_statistics_against_numpy(self):
        data = np.random.default_rng(1).gamma(2., size=(5000, 2, 2))+100
        blocks = iter(np.split(data, [2000, 4000]))
        def sampler(level, n, rng):
            part = next(blocks)
            return part[:, 0], part[:, 1]
        s = level_statistics(sampler, 1, 1., 5000, None, block=2000)
        d = data[:, 0]-data[:, 1]
        np.testing.assert_allclose(s.mean, d.mean(0), rtol=1e-11)
        np.testing.assert_allclose(s.variance, d.var(0, ddof=1), rtol=1e-11)
        np.testing.assert_allclose(s.kurtosis, ((d-d.mean(0))**4).mean(0)/d.var(0)**2, rtol=1e-10)
        np.testing.assert_allclose(s.coarse_variance, data[:, 1].var(0, ddof=1), rtol=1e-10)

    def test_variance_rates_match_theory(self):
        # Strong order 1/2 and 1 with a Lipschitz payoff: beta = 1 and 2.
        for statistics, theory in ((self.euler, 1), (self.milstein, 2)):
            beta = level_rates(statistics)[1]
            self.assertLess(abs(beta.value-theory), 0.15, beta)

    def test_telescoping(self):
        for statistics in (self.euler, self.milstein):
            self.assertLess(np.abs(consistency(statistics)).max(), 4)

    def test_consistency_detects_a_wrong_coarse_path(self):
        good = gbm_sampler(True)
        def bad(level, n, rng):
            fine, coarse = good(level, n, rng)
            return fine, 1.05*coarse
        self.assertGreater(np.abs(consistency(pilot(bad, 3, 60000, 3))).max(), 5)

    def test_estimates_reach_the_target_error(self):
        # 100 independent runs of a frozen plan against the Black-Scholes price.
        target = 0.1
        for milstein, statistics in ((False, self.euler), (True, self.milstein)):
            plan = make_plan(statistics, target)
            self.assertTrue(plan.met)
            sampler = gbm_sampler(milstein)
            runs = [run_plan(sampler, plan, costs(6), np.random.default_rng([milstein, 77, i])) for i in range(100)]
            errors = np.array([r.value-EXACT for r in runs])
            # chi-square with 100 degrees of freedom: 1.25 is about 3.9 standard deviations above 1 for the square
            self.assertLess(math.sqrt(np.mean(errors**2)), 1.25*target)
            covered = np.mean([r.interval[0] <= EXACT <= r.interval[1] for r in runs])
            self.assertGreaterEqual(covered, .9)
            self.assertLess(abs(np.std(errors, ddof=1)/np.mean([r.standard_error for r in runs])-1), .3)

    def test_allocation_is_optimal(self):
        statistics = artificial([1, .1, .01, .001], [9, 1, .25, .0625])
        plan = make_plan(statistics, .1)
        budget = .01-(abs(plan.bias)+plan.bias_error)**2
        spent = lambda n: sum(s.variance[0]/k for s, k in zip(statistics, n))
        self.assertLessEqual(spent(plan.samples), budget*(1+1e-12))
        n = np.array(plan.samples, dtype=float)
        # Moving effort between two levels at equal cost cannot lower the variance.
        for i, j in ((0, 1), (1, 0)):
            moved = n.copy()
            moved[i] *= 1.1
            moved[j] -= .1*n[i]*statistics[i].cost/statistics[j].cost
            self.assertGreater(spent(moved), spent(n))

    def test_bias_extrapolation_on_a_geometric_sequence(self):
        # X_l = 1 - 2^-l: the corrections are 2^-l and the bias left is 2^-L.
        statistics = artificial([0]+[2.**-l for l in range(1, 6)], [1]*6)
        bias, _ = remaining_bias(statistics)
        np.testing.assert_allclose(bias, [2.**-L for L in range(6)], rtol=1e-12)

    def test_plan_reports_an_unreachable_bias(self):
        statistics = artificial([1, .5, .4, .3], [1, 1, 1, 1])
        self.assertFalse(make_plan(statistics, .01).met)
        self.assertTrue(make_plan(statistics, 10.).met)

    def test_single_level_plan(self):
        plan = make_plan(self.milstein, .1, single_level=True, single_costs=[2*2**l for l in range(6)])
        self.assertEqual([n > 0 for n in plan.samples], [False]*plan.finest+[True])
        spent = self.milstein[plan.finest].fine_variance[0]/plan.samples[-1]
        self.assertLessEqual(spent+(abs(plan.bias)+plan.bias_error)**2, .01*(1+1e-9))
        with self.assertRaises(ValueError):
            make_plan(self.milstein, .1, single_level=True)

    def test_rate_fit(self):
        levels = np.arange(1, 7)
        fit = fit_rate(levels, 3*2.**(-1.5*levels), 1e-4*np.ones(6))
        self.assertAlmostEqual(fit.value, 1.5, places=10)
        self.assertTrue(math.isnan(fit_rate(levels, 1e-5*np.ones(6), 1e-4*np.ones(6)).value))


if __name__ == "__main__":
    unittest.main()
