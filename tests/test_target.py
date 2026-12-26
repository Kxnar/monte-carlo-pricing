from contextlib import redirect_stdout
import io
import sys
import unittest
from unittest.mock import patch

try:
    import scipy
except ImportError:
    scipy = None

from mcpricing.__main__ import main
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston
from mcpricing.target import PILOT, price_to_error

CONTRACT = AsianPut(100., tuple(i/12 for i in range(1, 13)), 1.)
PRICE = 3.970886534                                     # results/heston-reference-v1, case A


class TargetTests(unittest.TestCase):
    def test_black_scholes_needs_no_simulation(self):
        r = price_to_error(GBM(), CONTRACT, 1e-3, seed=1)
        self.assertEqual((r.price, r.standard_errors, r.n_paths), (asian_put_reference(GBM(), CONTRACT).price, None, 0))

    def test_the_error_is_reached(self):
        r = price_to_error(Heston(), CONTRACT, 2e-5, seed=1)
        self.assertGreater(r.n_paths, PILOT)
        self.assertLess(abs(r.standard_errors[0]/2e-5-1), .25)
        self.assertLess(abs(r.price-PRICE), 4*r.standard_errors[0])
        self.assertGreater(r.plain_paths, 1e6*r.n_paths)

    def test_time_steps_follow_the_gaps_between_fixings(self):
        # Two half-yearly fixings with one step each would leave a visible bias; the reference is the recursion.
        if scipy is None:
            self.skipTest("SciPy is not installed")
        from mcpricing.heston_asian_reference import heston_asian_put_references
        contract, model = AsianPut(100., (.5, 1.), 1.), Heston(v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)
        r = price_to_error(model, contract, 2e-4, seed=3)
        self.assertLess(abs(r.price-heston_asian_put_references(model, (.5, 1.), (100.,)).prices[0]), 4*r.standard_errors[0])

    @unittest.skipIf(scipy is None, "SciPy is not installed")
    def test_tiny_errors_use_the_recursion(self):
        r = price_to_error(Heston(), CONTRACT, 1e-6, seed=1)
        self.assertAlmostEqual(r.price, PRICE, delta=1e-8)
        self.assertIsNone(r.vega)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            price_to_error(Heston(), CONTRACT, 0., seed=1)
        with self.assertRaisesRegex(ValueError, "limit"):
            price_to_error(Heston(), CONTRACT, 1e-5, seed=1, max_paths=PILOT)

    def test_command(self):
        for options, expected in ((["--error", "0.01"], "Plain Monte Carlo would need"), (["--volatility", "0.3"], "recursion")):
            with patch.object(sys, "argv", ["mcpricing", "asian", *options]), redirect_stdout(io.StringIO()) as out:
                main()
            self.assertIn(expected, out.getvalue())


if __name__ == "__main__":
    unittest.main()
