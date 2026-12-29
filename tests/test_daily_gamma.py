"""Verify the daily panel design and scoring without using panel outcomes."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parents[1])]):
    from benchmarks import cycle_gamma as previous
    from benchmarks import daily_gamma as study


class DailyPlanTests(unittest.TestCase):
    def test_new_daily_contracts(self):
        pairs = [study.contract(i) for i in range(len(study.GRID))]
        self.assertEqual(len(set(pairs)), 30)
        self.assertFalse(set(pairs).intersection(previous.contract(i) for i in range(len(previous.GRID))))
        for (_, put), (m, _) in zip(pairs, study.GRID):
            self.assertEqual(put.maturity, m / 252)
            self.assertEqual(put.monitoring_times, tuple(j/252 for j in range(1, m+1)))

    def test_seeds_and_pair_balance(self):
        calls = list(study.order())
        self.assertEqual(len(calls), 3600)
        self.assertEqual(len(set(calls)), 3600)
        seeds = [study.identity(i, k, j, base)["seed"] for i, k, j in calls
                 for base in (study.EVAL, study.SETUP)]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertGreater(min(seeds), previous.EVAL_SEED + 1000*len(previous.GRID))
        for j in range(0, len(calls), 2):
            i, k, rep = calls[j]
            self.assertEqual(calls[j+1], (i, 1-k, rep))
        for i in range(len(study.GRID)):
            first = [k for case, k, _ in calls[::2] if case == i]
            self.assertEqual(len(first), study.REPEATS)
            self.assertEqual(first[::2], [1-k for k in first[1::2]])

    def test_reference_disagreement(self):
        with patch.object(study, "barrier_put_reference") as forward, \
                patch.object(study, "backward_check", return_value=(0., 0., 1.)):
            forward.return_value.gamma = 1. + 2*study.TOL
            forward.return_value.refinement = 0.
            self.assertEqual(study.reference(0)["failure"], "Reference disagreement")

    def test_synthetic_archive(self):
        cases = [dict(**study.parameters(i), gamma=1., backward=1., failure="") for i in range(len(study.GRID))]
        pilots = []

        def pilot(i, k, j, n, base):
            elapsed = [10, 20, 100, 25, 40, 50, 30][j] * 10**6
            pilots.append(dict(**study.identity(i, k, j, base), paths=n, wall_ns=elapsed, failure=""))
            return pilots[-1]

        counts = study.calibrate(pilot)
        self.assertEqual(counts[0, "integrated"], 16384)
        runs = [dict(**study.identity(i, k, j, study.EVAL), paths=counts[i, study.METHODS[k]],
                     wall_ns=study.TARGET_NS*(k+1), cpu_ns=study.TARGET_NS, gamma=0. if k == 0 else 3.,
                     se=0., transitions=0, choices=0, words=0, failure="") for i, k, j in study.order()]
        with patch.object(study, "DRAWS", 20):
            stats, comparisons = study.summarize(cases, pilots, runs)
            self.assertEqual(len(comparisons), 36)
            self.assertEqual(stats[0]["zero_se"], 60)
            self.assertEqual(stats[0]["zeros"], 60)
            self.assertAlmostEqual(stats[0]["largest_share"], 1/60)
            panel = comparisons[0]
            self.assertEqual(panel["adjusted_wins"], 30)
            self.assertEqual(panel["cpu_ratio"], 2.)
            for key in ("adjusted_ratio", "backward_ratio", "p025", "p975"):
                self.assertAlmostEqual(panel[key], 2*np.sqrt(2))
            for rows in (cases, pilots[2:], runs):
                rows[0]["failure"] = "Synthetic failure"
                self.assertEqual(study.summarize(cases, pilots, runs)[1][0]["status"], "incomplete")
                rows[0]["failure"] = ""
            cases[0]["gamma"] = 0.
            self.assertEqual(study.summarize(cases, pilots, runs)[1][0]["status"], "undefined")
            cases[0]["gamma"] = 1.
            with self.assertRaises(ValueError):
                study.summarize(cases, pilots, runs[:-1])
            runs[0]["paths"] += 1
            with self.assertRaisesRegex(ValueError, "paths"):
                study.summarize(cases, pilots, runs)
