"""Paired conditional-price checks and regression tests for the study."""
import csv
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing import conditioning
from mcpricing.conditional_cdf import cdf_remainder
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston
from mcpricing.prepared import prepare
from mcpricing.smooth_qmc import price_asian_smooth_rqmc
from mcpricing.split_greeks import price_with_greeks
from mcpricing.target import price_to_error

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT/"benchmarks")]):
    import numerical_error as study
    import conditional_reference as reference


def inputs(model, put, n, seed):
    mu, sd, z = study.draw(model, put.fixing_times, n, np.random.default_rng(seed))
    return model.spot, put.strike, mu[0], sd[0], z


PUT = AsianPut(100., (.5, 1.), 1.)


class IntegralTests(unittest.TestCase):
    def test_known_failure_in_price_units(self):
        model = GBM(rate=.05, volatility=.0001)
        put = AsianPut(100*math.exp(.303), (4., 8.), 8.)
        args = inputs(model, put, 4096, [408031, 34])
        known = conditioning.gbm_known_part(model, put)
        original = conditioning.smoothed_remainder(*args, backend="numpy")
        checked = reference.direct(*args)
        self.assertAlmostEqual(known+math.exp(-.4)*original.mean(), .164, delta=.0005)
        self.assertAlmostEqual(known+math.exp(-.4)*checked.mean(), 0., delta=.0001)
        np.testing.assert_allclose(cdf_remainder(*args), checked, atol=1e-12, rtol=0)
        self.assertEqual(study.screen(model, put), "reject")
        with self.assertRaisesRegex(ValueError, "wide"):
            prepare(model, put, "split", diagnostics=True)

    @unittest.skipUnless(importlib.util.find_spec("mpmath"), "install the reference extra")
    def test_reference_faults_stop_the_comparison(self):
        model = GBM(volatility=.4)
        with patch.object(study, "SIZES", (16,)):
            list(study.study(1, model, PUT))
            for name in ("exact", "direct"):
                original = getattr(study, name)
                with self.subTest(name=name), patch.object(study, name, lambda *args: original(*args)+.001):
                    with self.assertRaisesRegex(ArithmeticError, "mismatch"):
                        list(study.study(1, model, PUT))

    def test_damaged_weights_trip_both_checks(self):
        model = GBM(volatility=.4)
        args = inputs(model, PUT, 1024, 17)
        truth = reference.direct(*args)
        good = conditioning.smoothed_remainder(*args, backend="numpy")
        self.assertFalse(study.metrics(truth, good)["flag"])
        with patch.object(conditioning, "WEIGHTS", conditioning.WEIGHTS*0):
            bad = conditioning.smoothed_remainder(*args, backend="numpy")
            self.assertTrue(study.metrics(truth, bad)["flag"])
        with patch("mcpricing.prepared.WEIGHTS", np.zeros(6)):
            estimate = prepare(model, PUT, "split", diagnostics=True)(1024, 17)
        self.assertEqual(estimate.standard_error, 0.)
        self.assertGreater(estimate.numerical_error, 1e-6)
        self.assertAlmostEqual(estimate.numerical_error, math.exp(-model.rate)*truth.mean(), delta=1e-12)

    def test_deterministic_and_unbounded_lower_edge(self):
        # First fixing alone exceeds twice the strike on the second path.
        means = np.log([[1.4, 2.5], [.4, .1]])
        args = 100., 100., means, np.array([[0., 0.], [0., .3]]), np.ones((2, 2))
        np.testing.assert_allclose(cdf_remainder(*args), reference.direct(*args), rtol=0, atol=1e-12)


class DiagnosticTests(unittest.TestCase):
    def test_weighted_discrepancy_keeps_the_sobol_likelihood_ratio(self):
        from mcpricing.qmc import randomised_means
        from mcpricing.smooth_qmc import SCALE, WIDENED, widen

        model = GBM(volatility=.4)

        def offset(*args):
            return conditioning.smoothed_remainder(*args, backend="numpy")+.125

        weights = randomised_means(lambda z: [widen(z.T, WIDENED, SCALE)[1]], 1, 8, 4, 51)
        expected = math.exp(-model.rate)*.125*weights.mean()
        with patch("mcpricing.smooth_qmc.cdf_remainder", offset):
            checked = price_asian_smooth_rqmc(model, PUT, 8, 4, 51, backend="numpy", diagnostics=True)
        with patch("mcpricing.prepared.cdf_remainder", offset):
            prepared = prepare(model, PUT, "Rotated split", diagnostics=True)(32, 51)
        for result in checked, prepared:
            self.assertAlmostEqual(result.numerical_error, expected, delta=1e-13)

    def test_prepared_draws_and_sampling_unit(self):
        model = GBM(volatility=.4)
        for method in ("split", "Sobol split", "Rotated split"):
            with self.subTest(method=method):
                checked = prepare(model, PUT, method, diagnostics=True)(8192, 42)
                self.assertEqual(checked.price, prepare(model, PUT, method)(8192, 42))
                self.assertTrue(0 <= checked.numerical_error < 1e-11)
                if method == "split":
                    other = price_with_greeks(model, PUT, n_paths=8192, seed=42, diagnostics=True)
                    self.assertAlmostEqual(checked.standard_error, other.standard_errors[0], delta=1e-12)
                    self.assertIsNotNone(other.numerical_error)
                if method == "Rotated split":
                    other = price_asian_smooth_rqmc(model, PUT, 2048, 4, 42, diagnostics=True)
                    self.assertAlmostEqual(checked.standard_error, other.standard_error, delta=1e-12)
                    self.assertAlmostEqual(checked.numerical_error, other.numerical_error, delta=1e-12)
        with self.assertRaises(ValueError):
            prepare(model, PUT, "MC", diagnostics=True)

    def test_heston_opt_in_does_not_change_estimates(self):
        model = Heston()
        for fn in (lambda **kw: conditioning.price_heston_asian(model, PUT, n_paths=512, seed=5, **kw),
                   lambda **kw: price_asian_smooth_rqmc(model, PUT, 128, 4, 5, **kw),
                   lambda **kw: price_to_error(model, PUT, .01, seed=5, **kw)):
            default = fn()
            checked = fn(diagnostics=True)
            self.assertEqual(default, replace(checked, numerical_error=None))
            self.assertTrue(0 <= checked.numerical_error < 1e-9)


class RecordedTests(unittest.TestCase):
    def test_panel_and_decision(self):
        folder = ROOT/"results/numerical-error-v1"
        with (folder/"panel.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 75*2*3)
        for r in rows:
            for key in ("mean", "worst", "se", "paths", "negative", "exp", "erfc"):
                r[key] = float(r[key]) if r[key] else None
            r["flag"] = r["flag"] == "True"
            self.assertEqual(r["flag"], r["worst"] > 1e-6 or abs(r["mean"]) > max(1e-10, .01*r["se"]))
        self.assertFalse(study.decision(rows))
        self.assertFalse(any(r["flag"] for r in rows if r["method"] == "cdf"))
        flagged = {int(r["case"]) for r in rows if r["method"] == "six" and r["flag"]}
        self.assertEqual(flagged, {33, 34, 35, 36, 50, 51, 52, 62, 63, 64, 74, 75})

    def test_replay_preserves_the_original_misses(self):
        folder = ROOT/"results"
        with (folder/"numerical-error-v1/replay.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (folder/"contract-grid-v2/contracts.csv").open() as f:
            archived = {(r["id"], r["method"]): r for r in csv.DictReader(f) if r["method"].endswith("split")}
        self.assertEqual(len(rows), 240)
        for r in rows:
            original = archived.pop((r["case"], r["method"]))
            self.assertEqual(r["paths"], original["paths"])
            self.assertAlmostEqual(float(r["archived_rmse"]), float(original["holdout_rmse"]), delta=1e-15)
            self.assertLessEqual(float(r["replay_max"]), 1e-10)
            self.assertEqual(float(r["cdf_rmse"]) <= float(original["target"]), original["status"] == "pass")
        self.assertFalse(archived)
