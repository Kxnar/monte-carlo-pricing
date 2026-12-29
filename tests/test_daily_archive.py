"""Reconstruct the prespecified daily gamma comparison from the saved calls."""

import json
import os
from pathlib import Path
from statistics import median
import sys
import unittest
from unittest.mock import patch

from mcpricing import native
from mcpricing.cycle_gamma import estimate_spot_gamma

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT)]):
    from benchmarks import daily_gamma as study


class DailyArchiveTests(unittest.TestCase):
    folder = ROOT / "results/daily-gamma-v1"

    @classmethod
    def setUpClass(cls):
        cls.cases = study.read(cls.folder, "cases.csv")
        cls.pilots = study.read(cls.folder, "pilots.csv.gz")
        cls.runs = study.read(cls.folder, "runs.csv.gz")

    def test_budgets_and_references(self):
        self.assertEqual((len(self.cases), len(self.pilots), len(self.runs)), (30, 420, 3600))
        counts = {}
        for case in self.cases:
            self.assertFalse(case["failure"])
            self.assertLessEqual(abs(float(case["gamma"]) - float(case["backward"])), 1e-8)
            self.assertLessEqual(abs(float(case["change"])), 1e-8)
            for method in study.METHODS:
                rows = [r for r in self.pilots if r["case"] == case["case"] and r["method"] == method]
                self.assertFalse(any(r["failure"] for r in rows))
                rates = [int(r["paths"]) / int(r["wall_ns"]) for r in rows if int(r["rep"]) >= 2]
                self.assertEqual(len(rates), 5)
                counts[case["case"], method] = round(median(rates) * 40_000_000)
        for row in self.runs:
            self.assertFalse(row["failure"])
            self.assertEqual(int(row["paths"]), counts[row["case"], row["method"]])

    def test_reconstruct_tables(self):
        meta = json.loads((self.folder / "metadata.json").read_text(encoding="utf-8"))
        prior = json.loads((ROOT / "results/cycle-gamma-v1/metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["binary_sha256"], prior["binary_sha256"])
        for path, digest in prior["sha256"].items():
            self.assertEqual(meta["sha256"][path], digest)
        for name, digest in meta["data_sha256"].items():
            self.assertEqual(study.sha(self.folder / name), digest)
        stats, comparisons = study.summarize(self.cases, self.pilots, self.runs)
        for name, records in (("summary.csv", stats), ("comparisons.csv", comparisons)):
            for saved, computed in zip(study.read(self.folder, name), records, strict=True):
                self.assertEqual(saved.keys(), computed.keys())
                for key, value in computed.items():
                    if isinstance(value, str):
                        self.assertEqual(saved[key], value)
                    else:
                        self.assertAlmostEqual(float(saved[key]), value, delta=1e-12 * max(1., abs(value)))

    @unittest.skipUnless(native.available(), "requires the optional native extension")
    def test_replay(self):
        # Default to both methods at the shortest rare-payoff and longest narrow-band cases.
        if os.getenv("MCPRICING_REPLAY_DAILY") == "1":
            sample = self.pilots + self.runs
        else:
            sample = [r for r in self.runs if r["case"] in ("0", "29") and r["rep"] == "59"]
            self.assertEqual(len(sample), 4)
        for r in sample:
            with self.subTest(case=r["case"], method=r["method"], seed=r["seed"]):
                result = estimate_spot_gamma(*study.contract(int(r["case"])), method=r["method"],
                                             n_paths=int(r["paths"]), seed=int(r["seed"]))
                self.assertEqual(result.transitions, int(r["transitions"]))
                self.assertEqual(result.integer_choices, int(r["choices"]))
                self.assertEqual(result.random_words, int(r["words"]))
                self.assertAlmostEqual(result.gamma, float(r["gamma"]), delta=1e-10)
                self.assertAlmostEqual(result.gamma_se, float(r["se"]), delta=1e-10)
