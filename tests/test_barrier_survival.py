"""Test second-order survival derivatives against the existing first-order simulator."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing.barrier import DownAndOutPut, barrier_put_reference, estimate_oss_conditional
from mcpricing.gbm import GBM

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT)]):
    from benchmarks.barrier_survival import observations


class BarrierSurvivalTests(unittest.TestCase):
    def test_fixed_uniform_derivatives(self):
        model = GBM(100., .03, .01, .21)
        put = DownAndOutPut(109., 96., (.08, .2, .4, .75, 1.), 1.)
        n = 2048

        def result(bump):
            return estimate_oss_conditional(replace(model, spot=model.spot+bump), put, n_paths=n, seed=73)

        price, delta, gamma = observations(model, put, n, 73)
        ref = result(0.)
        for x, name in ((price, "price"), (delta, "delta")):
            self.assertAlmostEqual(x.mean(), getattr(ref, name), delta=1e-12)
            self.assertAlmostEqual(x.std(ddof=1)/np.sqrt(n), getattr(ref, name+"_se"), delta=1e-12)
        h = .001
        self.assertAlmostEqual(gamma.mean(), (result(h).delta-result(-h).delta)/(2*h), delta=1e-9)

    def test_against_quadrature(self):
        model = GBM(100., .02, .03, .31)
        put = DownAndOutPut(107., 88., (.1, .2, .5, 1.), 1.)
        ref = barrier_put_reference(model, put)
        n = 32768
        values = observations(model, put, n, 390)
        for x, expected in zip(values, (ref.price, ref.delta, ref.gamma)):
            self.assertLess(abs(x.mean()-expected), 5*x.std(ddof=1)/np.sqrt(n))
