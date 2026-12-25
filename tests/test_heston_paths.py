import math
import unittest
import numpy as np

from mcpricing.asian import _Moments
from mcpricing.gbm import AsianPut
from mcpricing.heston import Heston, heston_geometric_put, log_geometric_transform
from mcpricing.heston_paths import SCHEMES, exact_variance, simulate_averages, steps_per_path, upper_normal, _qe

FANG = Heston(rate=.02, dividend=.01, v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)
ANDERSEN = Heston(rate=0., v0=.04, kappa=.5, theta=.04, xi=1., rho=-.9)
POSITIVE = Heston(rate=-.01, dividend=.03, v0=.02, kappa=3., theta=.09, xi=.8, rho=.4)
QUARTERS = (.25, .5, .75, 1.)


def moments(sample, blocks, seed, block=4096):
    """Mean and standard error of each column of sample(rng, block)."""
    rng, total = np.random.default_rng(seed), None
    for _ in range(blocks):
        values = sample(rng, block)
        total = total or _Moments(values.shape[1])
        total.update(values)
    return total.mean, np.sqrt(np.diag(total.covariance)/total.n)


class HestonPathTests(unittest.TestCase):
    def assertConsistent(self, mean, error, exact, limit=4.5):
        z = (mean-np.asarray(exact))/error
        self.assertLess(np.abs(z).max(), limit, f"z = {z}, error = {error}")

    def test_upper_normal(self):
        x = np.linspace(-9, 9, 401)
        exact = np.array([.5*math.erfc(t/math.sqrt(2)) for t in x])
        self.assertLess(np.max(np.abs(upper_normal(x)/exact-1)), 1.3e-7)

    def test_variance_moments_in_one_step(self):
        # E and Var of v_t given v_0 are known; qe matches both by design and exact by law.
        h = .25
        for model in (FANG, ANDERSEN, POSITIVE):
            decay = math.exp(-model.kappa*h)
            mean = model.theta+(model.v0-model.theta)*decay
            variance = model.xi**2*(1-decay)/model.kappa*(model.v0*decay+.5*model.theta*(1-decay))
            v0 = lambda n: np.full(n, model.v0)
            draws = {"exact": lambda rng, n: exact_variance(model, v0(n), h, 1, rng)[1],
                     "qe": lambda rng, n: _qe(model, v0(n), h, rng.standard_normal((1, n)))[0]}
            for name, draw in draws.items():
                with self.subTest(model=model, scheme=name):
                    sample = lambda rng, n: (lambda v: np.column_stack((v, (v-mean)**2)))(draw(rng, n))
                    self.assertConsistent(*moments(sample, 60, 3), (mean, variance))

    def test_exact_variance_over_several_steps(self):
        t = 1.
        for model in (FANG, ANDERSEN):
            mean = model.theta+(model.v0-model.theta)*math.exp(-model.kappa*t)
            sample = lambda rng, n: exact_variance(model, np.full(n, model.v0), t/8, 8, rng)[-1][:, None]
            self.assertConsistent(*moments(sample, 40, 4), (mean,))

    def test_qe_forward_is_exact_on_a_coarse_grid(self):
        # The martingale correction gives E[A] without bias even at one step per quarter.
        for model in (FANG, ANDERSEN, POSITIVE):
            exact = model.spot*np.mean(np.exp((model.rate-model.dividend)*np.array(QUARTERS)))
            sample = lambda rng, n: simulate_averages(model, QUARTERS, (1,), n, rng, "qe")[0].T
            with self.subTest(model=model):
                self.assertConsistent(*moments(sample, 60, 5), (exact,))

    def test_european_and_geometric_puts(self):
        # The European put is the contract with one fixing. Euler needs a mild case.
        for scheme, model in (("euler", Heston()), ("qe", FANG), ("exact", FANG), ("exact", POSITIVE)):
            for times, steps in (((1.,), 64), (QUARTERS, 16)):
                exact = heston_geometric_put(model, AsianPut(100., times, 1.)).price
                discount = math.exp(-model.rate)
                sample = lambda rng, n: discount*np.maximum(
                    100-simulate_averages(model, times, (steps,), n, rng, scheme)[1].T, 0)
                with self.subTest(scheme=scheme, fixings=len(times)):
                    self.assertConsistent(*moments(sample, 30, 6), (exact,))

    def test_one_step_exact_scheme_against_the_transform(self):
        # E[G] from the transform, a payoff-free check of the joint law of all returns.
        times = tuple(np.arange(1, 13)/12)
        exact = FANG.spot*log_geometric_transform(FANG, times, [1.])[0].real
        sample = lambda rng, n: simulate_averages(FANG, times, (4,), n, rng, "exact")[1].T
        self.assertConsistent(*moments(sample, 40, 7), (exact,))

    def test_coarse_row_has_the_law_of_a_direct_simulation(self):
        # What the telescoping sum of a multilevel estimator relies on.
        for scheme in SCHEMES:
            def difference(rng, n):
                coupled = simulate_averages(ANDERSEN, QUARTERS, (4, 2), n, rng, scheme)
                direct = simulate_averages(ANDERSEN, QUARTERS, (2,), n, rng, scheme)
                put = lambda a: np.maximum(100-a, 0)
                return np.column_stack([f(c[1])-f(d[0]) for f in (put, np.square) for c, d in zip(coupled, direct)])
            with self.subTest(scheme=scheme):
                self.assertConsistent(*moments(difference, 40, 8), 0)

    def test_grids_converge_on_common_paths(self):
        # Exact variances: only the trapezoidal rule differs, so Var(difference) falls like h^2.
        rng = np.random.default_rng(9)
        a, _ = simulate_averages(FANG, QUARTERS, (16, 8, 4, 2), 40000, rng, "exact")
        variances = np.diff(a, axis=0).var(axis=1)
        rates = np.log2(variances[1:]/variances[:-1])
        self.assertTrue(np.all((rates > 1.7) & (rates < 2.3)), rates)

    def test_cost_and_validation(self):
        self.assertEqual(steps_per_path((4, 2), "qe"), 6)
        self.assertEqual(steps_per_path((4, 2), "exact"), 4)
        rng = np.random.default_rng(1)
        for counts in ((), (0,), (2, 4), (4, 4), (4, 3)):
            with self.assertRaises(ValueError):
                simulate_averages(FANG, QUARTERS, counts, 8, rng, "qe")
        with self.assertRaises(ValueError):
            simulate_averages(FANG, QUARTERS, (1,), 8, rng, "milstein")


if __name__ == "__main__":
    unittest.main()
