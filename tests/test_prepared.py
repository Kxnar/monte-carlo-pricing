"""Prepared prices use the same draws and conditioning as the original implementations."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from mcpricing.gbm import AsianPut, GBM
from mcpricing.prepared import METHODS, prepare
from mcpricing.smooth_qmc import price_asian_smooth_rqmc

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT/"benchmarks")]):
    from contract_grid import sample


class PreparedTests(unittest.TestCase):
    def test_same_draws_small_and_multiple_blocks(self):
        examples = ((GBM(rate=-.01, volatility=.8), AsianPut(85., (1., 2.), 2.)),
                    (GBM(), AsianPut(100., (.02, .09, .31, .4, .85, 1.), 1.)))
        for model, put in examples:
            for method in METHODS:
                price = prepare(model, put, method)
                for n in (16, 1024, 16400):
                    with self.subTest(method=method, n=n, fixings=put.fixing_times):
                        if method == "Rotated split":
                            expected = price_asian_smooth_rqmc(model, put, n//4, 4, 128, backend="numpy").price
                        else:
                            expected = sample(model, put, method, n, 128, slope=.94)
                        self.assertAlmostEqual(price(n, 128, .94), expected, delta=1e-10)

    def test_control_regressions_on_paths_and_net_means(self):
        model, put = GBM(), AsianPut(100., (.25, .5, .75, 1.), 1.)
        for method, paths in (("MC", 65536), ("Sobol", 256)):
            price = prepare(model, put, method)
            slope = price(paths, 123, fit=True)
            expected = sample(model, put, method, paths, 123, fit=True)
            self.assertAlmostEqual(slope, expected, delta=1e-10)
            self.assertAlmostEqual(price(512, 124, slope), sample(model, put, method, 512, 124, slope=expected),
                                   delta=1e-10)

    def test_inputs(self):
        model, put = GBM(), AsianPut(100., (.5, 1.), 1.)
        with self.assertRaises(ValueError):
            prepare(model, put, "MC")(16, 0)
        with self.assertRaises(ValueError):
            prepare(model, put, "MC")(1, 0, fit=True)
        with self.assertRaises(ValueError):
            prepare(model, put, "Sobol split")(13, 0)
        with self.assertRaises(ValueError):
            prepare(model, put, "Rotated split")(16, 0, fit=True)
        with self.assertRaises(ValueError):
            prepare(model, AsianPut(100., (1.,), 1.), "split")
