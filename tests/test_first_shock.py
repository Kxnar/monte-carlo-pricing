"""Check the price-only solver and scoring independently of the full experiment."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing.barrier import DownAndOutPut, barrier_put_reference
from mcpricing.gbm import GBM

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT)]):
    from benchmarks import first_shock as study, barrier_survival, gamma_replay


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


class RecordedBarrierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / "results/first-shock-v1"
        cls.followup = ROOT / "results/first-shock-survival-v1"
        cls.cases, cls.runs = study.read_data(cls.folder)
        with gzip.open(cls.followup / "runs.csv.gz", "rt", encoding="utf-8") as stream:
            cls.survival = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(stream)]
        cls.stats = study.summarize(cls.cases, cls.runs)
        cls.extra = barrier_survival.summarize(cls.cases, cls.survival)

    def test_all_contracts_seeds_and_references(self):
        self.assertEqual(len(self.cases), 36)
        self.assertEqual(len(self.runs), 1152)
        self.assertEqual(len(self.survival), 1152)
        for i, case in enumerate(self.cases):
            self.assertEqual(i, case["case"])
            self.assertEqual(study.GRID[i], (case["barrier"], case["volatility"], case["dates"]))
            for name in study.OUTPUTS:
                self.assertLess(abs(case[name] - case[name+"_backward"]), 1e-8)
            self.assertLess(case["refinement"], 1e-8)
        for k, (pair, extra) in enumerate(zip(self.runs, self.survival, strict=True)):
            i, j = divmod(k, 32)
            self.assertEqual((pair["case"], pair["rep"]), (i, j))
            self.assertEqual((extra["case"], extra["rep"]), (i, j))
            for seed, root in zip((pair["seed"], pair["cycle_seed"], extra["seed"]),
                                  (730000, 830000, 1030000)):
                self.assertEqual(seed, root + 64*i + j)
            self.assertEqual(pair["negative_prices"], 0)
        daily = [r["cycle_count"]/4096 for r in self.runs if self.cases[int(r["case"])]["dates"] == 252]
        self.assertAlmostEqual(np.mean(daily), 6.10336134, places=7)

    def test_archived_summaries_and_primary_statistic(self):
        for folder, expected in ((self.folder, self.stats), (self.followup, self.extra)):
            metadata = json.loads((folder/"metadata.json").read_text(encoding="utf-8"))
            for filename, digest in metadata["data_sha256"].items():
                self.assertEqual(hashlib.sha256((folder/filename).read_bytes()).hexdigest(), digest)
            with (folder/"summary.csv").open(encoding="utf-8") as stream:
                for row, target in zip(csv.DictReader(stream), expected, strict=True):
                    self.assertEqual(row.pop("quantity"), target["quantity"])
                    np.testing.assert_allclose([float(v) for v in row.values()], [target[k] for k in row],
                                               rtol=1e-12, atol=0)
        gamma = [s for s in self.stats if s["quantity"] == "gamma"]
        challenge = [s for s in self.extra if s["quantity"] == "gamma"]
        self.assertAlmostEqual(np.median([r["variance_ratio"] for r in gamma]), 17.11250012, places=7)
        self.assertTrue(all(r["conditional_rmse"] < r["score_rmse"] for r in gamma))
        self.assertEqual(sum(a["conditional_rmse"] > b["rmse"] for a, b in zip(gamma, challenge)), 29)
        self.assertEqual([sum(r[m+"_wrong_sign"] for r in gamma) for m in study.METHODS], [225, 59, 68])
        self.assertEqual(sum(r["wrong_sign"] for r in challenge), 56)

    def test_replay_two_seeds(self):
        for i, j in ((0, 0), (35, 31)):
            for result, record in ((study.repetition(i, j), self.runs[i*32+j]),
                                   (barrier_survival.repetition(i, j), self.survival[i*32+j])):
                np.testing.assert_allclose([result[k] for k in record], list(record.values()),
                                           rtol=1e-9, atol=1e-12)

    def test_offline_rounding_preserves_sign_and_coverage(self):
        script = (ROOT/"demo/barrier/gamma-data.js").read_text(encoding="utf-8")
        self.assertEqual(script, gamma_replay.script())
        for i, item in enumerate(gamma_replay.replay()):
            for j, series in enumerate(item["series"]):
                if j < 3:
                    row, prefix = self.stats[3*i+2], study.METHODS[j] + "_"
                else:
                    row, prefix = self.extra[3*i+2], ""
                x, se = np.array(series).T
                self.assertEqual(sum(x * item["gamma"] < 0), row[prefix+"wrong_sign"])
                self.assertEqual(sum(abs(x - item["gamma"]) <= 1.96 * se), row[prefix+"covered"])
                self.assertAlmostEqual(np.sqrt(np.mean((x-item["gamma"])**2)) / row[prefix+"rmse"],
                                       1., delta=1e-6)
