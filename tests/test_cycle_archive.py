"""The archived gamma comparison must be reproducible without timing a new run."""

import csv
import gzip
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing import native
from mcpricing.cycle_gamma import estimate_spot_gamma

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT)]):
    from benchmarks import cycle_gamma as study
    from benchmarks.cycle_report import summarize


class CycleArchiveTests(unittest.TestCase):
    folder = ROOT / "results/cycle-gamma-v1"

    @classmethod
    def read(cls, name):
        reader = gzip.open if name.endswith(".gz") else open
        with reader(cls.folder / name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_frozen_paths_and_independent_references(self):
        cases = self.read("cases.csv")
        for i, (c, params) in enumerate(zip(cases, study.GRID, strict=True)):
            self.assertEqual(int(c["case"]), i)
            self.assertEqual((float(c["barrier"]), float(c["volatility"]), int(c["dates"])), params)
            self.assertLess(abs(float(c["gamma"]) - float(c["gamma_backward"])), 1e-8)
        pilots = self.read("pilots.csv.gz")
        counts = {}
        for i in range(len(cases)):
            for k, method in enumerate(study.METHODS):
                rows = [r for r in pilots if int(r["case"]) == i and r["method"] == method]
                self.assertEqual([int(r["seed"]) for r in rows],
                                 [study.SETUP_SEED + 1000*i + 100*k + j for j in range(study.PILOTS+2)])
                rates = [int(r["paths"]) / int(r["wall_ns"]) for r in rows[2:]]
                counts[i, method] = round(np.median(rates) * study.TARGET_NS)
        for row in self.read("runs.csv.gz"):
            self.assertEqual(int(row["paths"]), counts[int(row["case"]), row["method"]])

    def test_rebuild_comparisons(self):
        metadata = json.loads((self.folder / "metadata.json").read_text(encoding="utf-8"))
        for filename, expected in metadata["data_sha256"].items():
            self.assertEqual(study.sha(self.folder / filename), expected)
        stats, comparisons = summarize(self.read("cases.csv"), self.read("runs.csv.gz"))
        for name, records in (("summary.csv", stats), ("comparisons.csv", comparisons)):
            for saved, computed in zip(self.read(name), records, strict=True):
                self.assertEqual(saved.keys(), computed.keys())
                for key, value in computed.items():
                    if isinstance(value, str):
                        self.assertEqual(saved[key], value)
                    else:
                        self.assertAlmostEqual(float(saved[key]), value, delta=1e-12 * max(1., abs(value)))

    @unittest.skipUnless(native.available(), "requires the optional native extension")
    def test_replay_long_schedules(self):
        sample = [r for r in self.read("runs.csv.gz") if r["case"] in ("31", "43") and r["rep"] == "59"]
        self.assertEqual(len(sample), 6)
        for r in sample:
            result = estimate_spot_gamma(*study.contract(int(r["case"])), method=r["method"],
                                         n_paths=int(r["paths"]), seed=int(r["seed"]))
            self.assertEqual(result.transitions, int(r["transitions"]))
            self.assertEqual(result.random_words, int(r["words"]))
            self.assertAlmostEqual(result.gamma, float(r["gamma"]), delta=1e-10)
            self.assertAlmostEqual(result.gamma_se, float(r["se"]), delta=1e-10)
