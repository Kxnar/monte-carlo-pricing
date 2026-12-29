"""Check the price-only solver and scoring independently of the full experiment."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing.barrier import DownAndOutPut, barrier_put_reference
from mcpricing.gbm import GBM

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT)]):
    from benchmarks import first_shock as study


class FirstShockTests(unittest.TestCase):
    def test_backward_price_and_spot_bumps(self):
        model = GBM(100, .025, .04, .18)
        for m in (1, 15, 60):
            put = DownAndOutPut(106, 93, tuple(.7*i/m for i in range(1, m+1)), .7)
            ref = barrier_put_reference(model, put)
            independent = study.backward_check(model, put, *study.CHECKS[-1])
            np.testing.assert_allclose(independent, [ref.price, ref.delta, ref.gamma], rtol=0, atol=1e-8)

    def test_zero_variance_is_retained(self):
        case = dict(case=0, price=0., delta=-1., gamma=1.)
        runs = []
        for j in range(32):
            run = dict(case=0, rep=j)
            for method in study.METHODS:
                for name in study.OUTPUTS:
                    run[method+"_"+name] = 0.
                    run[method+"_"+name+"_var"] = 0.
            run["score_gamma"] = -1. if j == 0 else 1.
            run["score_gamma_var"] = 4096.
            runs.append(run)
        price, delta, gamma = study.summarize([case], runs)
        self.assertIsNone(gamma["variance_ratio"])
        self.assertEqual(price["conditional_covered"], 32)
        self.assertEqual(delta["conditional_covered"], 0)
        self.assertEqual(delta["conditional_zero_var"], 32)
        self.assertEqual(delta["conditional_wrong_sign"], 0)
        self.assertEqual(gamma["score_covered"], 31)
        self.assertEqual(gamma["score_wrong_sign"], 1)
        self.assertEqual(gamma["score_mae"], 2/32)
        self.assertAlmostEqual(gamma["score_rmse"], np.sqrt(4/32))
        with self.assertRaises(ValueError):
            study.summarize([case], runs[:-1])
