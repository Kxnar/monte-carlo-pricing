"""Regress the published grid, sample counts and headline without a full grid rerun."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT/"benchmarks")]):
    import barrier_sign as study

try:
    import scipy
except ImportError:
    scipy = None


class BarrierSignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = (ROOT/"demo/barrier/data.js").read_text(encoding="utf-8")
        cls.data = json.loads(script.removeprefix("const experiment = ").strip().removesuffix(";"))

    @unittest.skipUnless(scipy, "adaptive quadrature requires SciPy")
    def test_independent_terminal_check(self):
        ref, _ = study.check(study.MODEL, study.PUT)
        direct = study.terminal_integrals()
        self.assertAlmostEqual(ref.true_delta, direct["score"], places=12)
        self.assertAlmostEqual(ref.true_delta, direct["price_bump"], places=9)
        self.assertAlmostEqual(ref.expected_naive_delta, direct["naive"], places=12)
        self.assertLess(ref.expected_naive_delta, 0)
        self.assertGreater(ref.true_delta, 0)

    def test_grid(self):
        rows = self.data["rows"]
        expected = [(n, v, b) for n in (1, 4) for v in study.VOLS for b in study.BARRIERS]
        self.assertEqual([(r["count"], r["vol"], r["barrier"]) for r in rows], expected)
        self.assertEqual((self.data["repeats"], self.data["paths"]), (32, 4096))
        self.assertLess(max(self.data["max_errors"]), 1e-7)
        for n, reversals, totals in [(1, 35, [1120, 472, 5, 39, 0]), (4, 62, [1984, 71, 44, 17, 9])]:
            batch = [r for r in rows if r["count"] == n]
            self.assertEqual(sum(r["naive"]*r["delta"] < 0 for r in batch), reversals)
            self.assertEqual([sum(r["scores"][i][0] for r in batch) for i in range(5)], totals)
            for row in batch:
                for wrong, zero, excludes, rmse in row["scores"]:
                    self.assertTrue(0 <= excludes <= wrong <= 32-zero)
                    self.assertGreaterEqual(rmse, 0)

    def test_replay_opening_case(self):
        j, row = next((i, r) for i, r in enumerate(self.data["rows"])
                      if (r["count"], r["barrier"], r["vol"]) == (1, 98, 25))
        fns, bump = study.methods(study.MODEL, study.PUT, 10000+j)
        self.assertEqual(row["bump"], bump)
        run = self.data["trace"][2]
        self.assertEqual(run["n"], 4096)
        for fn, pair in zip(fns, run["estimates"], strict=True):
            r = fn(study.MODEL, study.PUT, n_paths=run["n"], seed=314159)
            np.testing.assert_allclose([r.delta, r.delta_se], pair, atol=1e-10)
        self.assertEqual([r["n"] for r in self.data["trace"]], [4**i for i in range(4, 11)])
        for r in self.data["trace"]:
            naive, se = r["estimates"][0]
            self.assertLess(naive+1.96*se, 0)
            self.assertAlmostEqual(r["estimates"][-1][0], row["delta"], places=12)

    def test_scoring_distinguishes_zero_and_wrong_side(self):
        from types import SimpleNamespace
        runs = [SimpleNamespace(delta=v, delta_se=se) for v, se in
                [(-1., .1), (-1., 1.), (0., 0.), (1., .1)]]
        self.assertEqual(study.score(runs, .2)[:3], [2, 1, 1])
        self.assertEqual(study.score(runs, -.2)[:3], [1, 1, 1])
