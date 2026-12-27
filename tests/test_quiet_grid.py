"""Validate the frozen comparison without running price simulations."""
import csv
import hashlib
from pathlib import Path
from statistics import median
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT/"benchmarks")]):
    import quiet_grid as replay
    import quiet_report as report


class QuietGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.published = report.inputs(report.FOLDER)
        with (report.FOLDER/"ratios.csv").open() as file:
            cls.rows = list(csv.DictReader(file))

    def test_complete_and_quiet(self):
        d = self.data
        self.assertEqual(d["v2_sha256"], hashlib.sha256((replay.V2/"runs.json.xz").read_bytes()).hexdigest())
        self.assertEqual(d["pairs"], 64)
        self.assertEqual(d["original"], replay.ORIGINAL)
        self.assertEqual(d["main"], replay.MAIN)
        self.assertGreaterEqual(d["before"][-1][0], 120)
        self.assertTrue(all(load < 1 for _, load in d["before"]))
        self.assertTrue(d["mains_at_end"])
        self.assertEqual(d["governor"], d["final_governor"])
        self.assertEqual(tuple(d["check"]), replay.CHECK)
        self.assertEqual({(n, m) for n, methods in d["cases"].items() for m in methods}, set(self.published))
        for methods in d["cases"].values():
            for m, trials in methods.items():
                self.assertEqual(len(trials), 64)
                for row in trials:
                    self.assertEqual(len(row), 8)
                    self.assertTrue(all(t > 0 for t in row[:6:2]))
                    self.assertEqual(row[6] == 0, m.endswith("split"))
                    self.assertTrue(all(v is None or 0 <= v <= 2.5 for v in row[1::2]))

    def test_report_uses_published_flags_and_paired_medians(self):
        self.assertEqual(len(self.rows), 80*5)
        wins = {"MC": set(), "Sobol": set()}
        for r in self.rows:
            name, control, split = r["id"], r["control"], r["split"]
            if r["comparison"] == "Rule":
                self.assertEqual(self.published[name, split]["rule_choice"], "True")
            both = all(self.published[name, m]["status"] == "pass" for m in (control, split))
            self.assertEqual(r["comparable"], str(both))
            methods = self.data["cases"][name]
            for phase, indices in zip(report.COSTS, ((0,), (2, 4), (2, 4, 6))):
                expected = median(sum(a[i] for i in indices)/sum(b[i] for i in indices)
                                  for a, b in zip(methods[control], methods[split], strict=True))
                self.assertEqual(float(r[phase]), expected)
            if name.startswith("N") and r["comparison"] == "Rule" and both:
                self.assertGreater(float(r["repeat"]), 1)
                wins[control].add(name)
        self.assertEqual(len(wins["Sobol"]), 20)
        self.assertEqual(len(wins["Sobol"] & wins["MC"]), 15)
        ratios = [float(r["repeat"]) for r in self.rows if r["id"] in wins["Sobol"]
                  and r["control"] == "Sobol" and r["comparison"] == "Rule"]
        self.assertEqual(round(median(ratios), 2), 3.63)
        self.assertEqual(round(min(ratios), 2), 1.96)

    def test_revision_comparison(self):
        with (report.FOLDER/"revisions.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4*5*2)
        for r in rows:
            pairs = self.data["check"][r["id"]][r["method"]]
            self.assertEqual(len(pairs), 64)
            k = 0 if r["phase"] == "setup" else 2
            self.assertEqual(float(r["main_over_original"]), median(b[k]/a[k] for a, b in pairs))
