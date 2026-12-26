import math
import unittest
import numpy as np

from mcpricing.asian import geometric_put
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston, _riccati, half_line, heston_geometric_put, log_geometric_transform

MONTHLY = [round(365*i/12) for i in range(1, 13)]
MODELS = {
    "variance stays positive": Heston(),
    "Fang and Oosterlee": Heston(rate=0., v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711),
    "Andersen case I": Heston(rate=0., v0=.04, kappa=.5, theta=.04, xi=1., rho=-.9),
    "positive correlation": Heston(rate=-.01, dividend=.03, v0=.02, kappa=3., theta=.09, xi=.8, rho=.4),
}


def contract(strike, days):
    times = tuple(d/365 for d in days)
    return AsianPut(strike, times, times[-1])


def quantlib_put(model, strike, days, integral_limit=400.):
    import QuantLib as ql
    settings, day = ql.Settings.instance(), ql.Date(12, ql.October, 2026)
    original = settings.evaluationDate
    try:
        settings.evaluationDate = day
        curve = lambda r: ql.YieldTermStructureHandle(ql.FlatForward(day, r, ql.Actual365Fixed()))
        process = ql.HestonProcess(curve(model.rate), curve(model.dividend), ql.QuoteHandle(ql.SimpleQuote(model.spot)),
                                   model.v0, model.kappa, model.theta, model.xi, model.rho)
        payoff, exercise = ql.PlainVanillaPayoff(ql.Option.Put, strike), ql.EuropeanExercise(day+days[-1])
        if len(days) == 1:
            option = ql.VanillaOption(payoff, exercise)
            option.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(process), 1e-12, 100000))
        else:
            option = ql.DiscreteAveragingAsianOption(ql.Average.Geometric, 1., 0, [day+d for d in days], payoff, exercise)
            option.setPricingEngine(ql.AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(process, integral_limit))
        return option.NPV()
    finally:
        settings.evaluationDate = original


def random_case(rng, largest):
    model = Heston(rate=0., v0=rng.uniform(0, .5), kappa=10**rng.uniform(-2, 1.2), theta=10**rng.uniform(-3, 0),
                   xi=10**rng.uniform(-1.5, .6), rho=rng.uniform(-.99, .99))
    return model, np.sort(rng.uniform(.01, 10, rng.integers(1, largest)))


class HestonTransformTests(unittest.TestCase):
    def test_european_against_quantlib(self):
        try:
            import QuantLib  # noqa: F401
        except ImportError:
            self.skipTest("QuantLib is not installed")
        for name, model in MODELS.items():
            for days in ([91], [365], [3650]):
                for strike in (80., 100., 120.):
                    with self.subTest(model=name, days=days, strike=strike):
                        self.assertAlmostEqual(heston_geometric_put(model, contract(strike, days)).price,
                                               quantlib_put(model, strike, days), delta=1e-9)

    def test_geometric_asian_against_quantlib(self):
        """QuantLib cuts its integral at 100 by default, which is worth 0.016 in
        Andersen's case; at 400 the remaining gap is QuantLib's own quadrature."""
        try:
            import QuantLib  # noqa: F401
        except ImportError:
            self.skipTest("QuantLib is not installed")
        for name, model in MODELS.items():
            with self.subTest(model=name):
                self.assertAlmostEqual(heston_geometric_put(model, contract(100., MONTHLY)).price,
                                       quantlib_put(model, 100., MONTHLY), delta=2e-5)

    def test_black_scholes_limit(self):
        """With v0 = theta the distance to GBM falls like xi^2 when rho = 0."""
        exact = geometric_put(GBM(), contract(100., MONTHLY))
        gap = [heston_geometric_put(Heston(kappa=1., xi=xi, rho=0.), contract(100., MONTHLY)).price-exact
               for xi in (.02, .01)]
        self.assertLess(abs(gap[1]), 2e-4)
        self.assertAlmostEqual(gap[0]/gap[1], 4, delta=.02)

    def test_exponent_against_ode(self):
        """Integrate the Riccati equations by RK4. Comparing the exponent and not
        only its exponential would expose a wrong branch of the logarithm."""
        rng, steps = np.random.default_rng(2), 4000
        for _ in range(12):
            model, times = random_case(rng, 5)
            z = .5+1j*10**rng.uniform(-1, 1.3, 8)
            A = D = B = E = np.zeros(8, dtype=complex)
            gaps = np.diff(times, prepend=0.)
            for k in range(len(gaps)-1, -1, -1):
                a, h = z*(len(gaps)-k)/len(gaps), gaps[k]/steps
                more, D = _riccati(model, a, D, gaps[k])
                A = A+more
                slope = lambda y: .5*model.xi**2*y*y-(model.kappa-model.rho*model.xi*a)*y+.5*(a*a-a)
                for _ in range(steps):
                    k1 = slope(E); k2 = slope(E+h/2*k1); k3 = slope(E+h/2*k2); k4 = slope(E+h*k3)
                    B = B+model.kappa*model.theta*h*(E+h/6*(k1+k2+k3))
                    E = E+h/6*(k1+2*k2+2*k3+k4)
            np.testing.assert_allclose(D, E, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(A, B, rtol=1e-5, atol=1e-7)

    def test_equal_roots(self):
        """d = 0 at this real z, where the textbook form of the solution is 0 / 0."""
        model, z = Heston(rate=0., kappa=1., xi=.5, rho=0.), (1+math.sqrt(17))/2
        at, below, above = log_geometric_transform(model, (1.,), [z, z-1e-5, z+1e-5]).real
        self.assertAlmostEqual(at, (below+above)/2, delta=1e-10)

    def test_variance_starting_at_zero(self):
        """The transform decays very slowly here. QuantLib needs v0 > 0."""
        try:
            import QuantLib  # noqa: F401
        except ImportError:
            self.skipTest("QuantLib is not installed")
        hard = dict(rate=0., kappa=.5, theta=.02, xi=1.5, rho=-.9)
        self.assertAlmostEqual(heston_geometric_put(Heston(v0=0., **hard), contract(100., [30])).price,
                               quantlib_put(Heston(v0=1e-12, **hard), 100., [30]), delta=1e-9)

    def test_transform_is_a_moment(self):
        """|E[G^(1/2 + iu)]| <= E[G^(1/2)] fails quickly if a branch is wrong."""
        rng = np.random.default_rng(1)
        for _ in range(300):
            model, times = random_case(rng, 30)
            phi = log_geometric_transform(model, times, .5+1j*10**rng.uniform(-3, 3.5, 100))
            bound = log_geometric_transform(model, times, [.5])[0].real
            self.assertTrue(np.all(np.abs(phi) <= bound*(1+1e-9)))
        self.assertAlmostEqual(log_geometric_transform(Heston(), (1.,), [1.])[0].real, math.exp(.03), delta=1e-13)

    def test_delta_and_refinement(self):
        model, asian = MODELS["Fang and Oosterlee"], contract(100., MONTHLY)
        result = heston_geometric_put(model, asian)
        self.assertLess(result.refinement, 1e-7)
        self.assertAlmostEqual(result.price, heston_geometric_put(model, asian, tolerance=1e-14).price, delta=1e-12)
        bumped = [heston_geometric_put(Heston(**{**model.__dict__, "spot": s}), asian).price for s in (100.001, 99.999)]
        self.assertAlmostEqual(result.delta, (bumped[0]-bumped[1])/.002, delta=1e-8)

    def test_half_line(self):
        f = lambda u: np.stack((2/(np.exp(3*np.minimum(u, 200))+np.exp(-3*u))+0j,       # 1 / cosh(3 u)
                                np.exp(2j*u-u*u/2)))
        values, _, points = half_line(f, 1e-8)
        self.assertAlmostEqual(values[0], math.pi/6, delta=1e-13)
        self.assertAlmostEqual(values[1], math.sqrt(math.pi/2)*math.exp(-2), delta=1e-13)
        self.assertLess(points, 600)
        with self.assertRaises(ArithmeticError):
            half_line(lambda u: np.ones((1, len(u))), 1e-8)

    def test_rejects_bad_parameters(self):
        for bad in (dict(xi=0.), dict(rho=1.), dict(v0=-.1), dict(kappa=float("nan"))):
            with self.subTest(bad), self.assertRaises(ValueError):
                Heston(**bad)


if __name__ == "__main__":
    unittest.main()
