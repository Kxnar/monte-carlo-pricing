"""Checks of the timing protocol without using any benchmark estimates."""

from collections import Counter
import itertools
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parents[1])]):
    from benchmarks import cycle_gamma as study
    from benchmarks.cycle_report import call_stats, comparison, summarize


class GammaTimingTests(unittest.TestCase):
    def test_balanced_order_and_disjoint_seeds(self):
        calls = list(study.order())
        self.assertEqual(len(calls), len(study.GRID) * len(study.METHODS) * study.REPEATS)
        self.assertEqual(len(set(calls)), len(calls))
        for i in range(len(study.GRID)):
            sample = [(k, j) for case, k, j in calls if case == i]
            self.assertEqual([j for k, j in sample], np.repeat(range(study.REPEATS), 3).tolist())
            orders = [tuple(k for k, j in sample[p:p+3]) for p in range(0, len(sample), 3)]
            self.assertEqual(Counter(orders), {o: study.REPEATS//6 for o in itertools.permutations(range(3))})
        seeds = [base + i*1000 + k*100 + j for i, k, j in calls for base in (study.SETUP_SEED, study.EVAL_SEED)]
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_cost_scaling_coverage_and_failure(self):
        case = dict(case=0, dates=4, gamma=1.)
        rows = [dict(paths=4, gamma=x, se=s, wall_ns=ns, cpu_ns=ns, transitions=8, choices=8,
                     words=24, failure="") for x, s, ns in ((-1., 0., 40_000_000), (2., 1., 120_000_000))]
        indices = np.array([[0, 1], [0, 0], [1, 1]])
        r, boot = call_stats(case, "integrated", rows, indices)
        self.assertEqual((r["covered"], r["wrong_sign"], r["zero_se"]), (1, 1, 1))
        self.assertEqual((r["mae"], r["variance"]), (1.5, 2.))
        self.assertAlmostEqual(r["rmse"], np.sqrt(2.5))
        self.assertAlmostEqual(r["adjusted_rmse"], np.sqrt(5.))
        np.testing.assert_allclose(boot, np.sqrt([5., 4., 3.]))
        rows[0]["failure"] = "arithmetic error"
        bad, _ = call_stats(case, "cycles", rows, indices)
        self.assertEqual(bad["failed"], 1)
        stats = {(0, "integrated"): r, (0, "cycles"): bad}
        self.assertEqual(comparison("original", 4, [0], "cycles", stats, {})["status"], "incomplete")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize([case], [])
