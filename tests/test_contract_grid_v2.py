"""Validate the unseen panel, frozen rule, pilot selection and reported results."""
import io
import json
import lzma
import math
from pathlib import Path
import statistics
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT/"benchmarks")]):
    import contract_grid_v2 as grid
    import contract_grid_v2_report as report


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = report.read(report.FOLDER/"runs.json.xz")

    def test_frozen_inputs_and_rule(self):
        self.assertEqual(len(self.records), 80)
        self.assertEqual(len({(c["put"]["strike"], c["model"]["volatility"], c["put"]["maturity"],
                               len(c["put"]["fixing_times"]), c["model"]["rate"]) for c in self.records}), 80)
        for c, (name, target, model, put) in zip(self.records, grid.cases(), strict=True):
            self.assertEqual(c["name"], name)
            self.assertEqual(c["target"], target)
            self.assertEqual(c["model"], vars(model))
            self.assertEqual(c["put"]["strike"], put.strike)
            self.assertEqual(tuple(c["put"]["fixing_times"]), put.fixing_times)
            self.assertEqual(c["rule"], "Rotated split" if model.volatility*math.sqrt(put.maturity) >= .8 else "split")
            self.assertLessEqual(c["change"], target/100)
        new = report.panel(self.records, "N")
        for field, key, low, high in (("put", "strike", 60, 120), ("model", "volatility", .2, .8),
                                      ("put", "maturity", .5, 2), ("model", "rate", -.01, .05)):
            bins = sorted(int(24*(c[field][key]-low)/(high-low)) for c in new)
            self.assertEqual(bins, list(range(24)))

    def test_first_passing_budget_and_held_out_failures(self):
        for c in self.records:
            def passes(rows):
                return statistics.mean((row[0]-c["reference"])**2 for row in rows) <= c["target"]**2

            self.assertEqual(list(c["methods"]), list(grid.METHODS))
            for m, run in c["methods"].items():
                with self.subTest(name=c["name"], method=m):
                    pilots, held = run["pilots"], run["holdout"]
                    self.assertTrue(1 <= len(pilots) <= 20)
                    self.assertTrue(all(len(p) == 32 for p in pilots))
                    self.assertFalse(any(map(passes, pilots[:-1])))
                    self.assertEqual(len(held), 64 if passes(pilots[-1]) else 0)
                    if not held:
                        self.assertEqual(len(pilots), 20)
                    self.assertEqual(len(run["fits"]), {"MC": 1, "Sobol": len(pilots)}.get(m, 0))
                    self.assertLessEqual(run["setup"][1], 2.5)
                    for rows in [held, run["fits"], *pilots]:
                        self.assertTrue(all(math.isfinite(x) and t > 0 and 0 <= load <= 2.5 for x, t, load in rows))
            for control, split in report.PAIRS:
                selected = c["rule"] if split == "Rule" else split
                a, b = (c["methods"][m]["holdout"] for m in (control, selected))
                expected = None
                if a and b and passes(a) and passes(b):
                    expected = statistics.median(x[1]/y[1] for x, y in zip(a, b))
                self.assertEqual(report.ratio(c, control, split), expected)

    def test_profile_tolerance_and_report(self):
        with lzma.open(report.FOLDER/"compare.json.xz", "rt") as file:
            rows = json.load(file)
        self.assertEqual(len(rows), 3*5*4)
        for r in rows:
            self.assertEqual(len(r["pairs"]), 32)
            for a, b in r["pairs"]:
                self.assertLessEqual(abs(a[0]-b[0]), 1e-10)
        findings = (report.FOLDER/"FINDINGS.md").read_text(encoding="utf-8")
        for func, data in ((report.tables, self.records), (report.profile_table, rows)):
            with redirect_stdout(io.StringIO()) as output:
                func(data)
            self.assertIn(output.getvalue().strip(), findings)
