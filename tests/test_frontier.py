"""Check the published target table against individual runs, including misses."""
import csv
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "frontier-v1"


with patch.object(sys, "path", [*sys.path, str(ROOT / "benchmarks")]):
    import frontier
    import matched_accuracy


class FrontierTests(unittest.TestCase):
    def test_single_control_replays_without_the_other_two(self):
        data = json.loads((RESULTS / "frontier-monthly-K100.json").read_text(encoding="utf-8"))
        row = next(r for r in data["rows"] if r[:3] == ["geometric", 4096, 0])
        with patch.object(frontier.Problem, "controls", side_effect=AssertionError("extra controls")):
            price, se, *_ = frontier.estimate(data["problem"], *row[:3])
        self.assertAlmostEqual(price, row[3], delta=1e-12)
        self.assertAlmostEqual(se, row[4], delta=1e-12)

    def test_refused_recursion_is_recorded_without_losing_other_runs(self):
        with tempfile.TemporaryDirectory() as folder, patch.multiple(
            frontier, METHODS=("smooth",), BUDGETS=(1024,), RUNS=1, RECURSION_RUNS=1,
            HESTON_LADDER=({}, {}), environment_metadata=lambda: {},
        ), patch.object(frontier, "recursion", side_effect=[ArithmeticError("coarse grid"), (3.3, 0, 0, 1)]):
            frontier.run("B-100", Path(folder))
            data = json.loads((Path(folder) / "frontier-B-100.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["refusals"]), 1)
        self.assertEqual(data["refusals"][0]["reason"], "coarse grid")
        self.assertCountEqual([r[0] for r in data["rows"]], ["smooth", "recursion"])

    def test_only_measured_budgets_can_meet_a_target(self):
        report = subprocess.check_output(
            [sys.executable, "benchmarks/frontier.py", "targets", "--output", str(RESULTS)],
            cwd=ROOT, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertIn(report.strip(), (RESULTS / "FINDINGS.md").read_text(encoding="utf-8"))
        expected_lines = []
        for name in frontier.PROBLEMS:
            data = json.loads((RESULTS / f"frontier-{name}.json").read_text(encoding="utf-8"))
            summary = frontier.summarise(data)
            for target in (1e-2, 1e-3, 1e-4, 1e-5):
                times = frontier.time_to(summary, target)
                for method in ("plain", "geometric", "three", "split", "smooth", "rqmc", "recursion"):
                    with self.subTest(name=name, target=target, method=method):
                        rows = [r for r in data["rows"] if r[0] == method]
                        expected = None
                        for budget in sorted({r[1] for r in rows}):
                            runs = [r for r in rows if r[1] == budget]
                            mse = statistics.mean((r[3] - data["reference"])**2 for r in runs)
                            if math.sqrt(mse) <= target:
                                expected = statistics.median(r[6] for r in runs)
                                break
                        self.assertEqual(times[method], expected)
                if times["geometric"] is not None and times["smooth"] is not None:
                    expected_lines.append(f"| {name} | {target:.0e} | {times['geometric']:.3g} | {times['smooth']:.3g} |")
        self.assertEqual(report.splitlines()[2:], expected_lines)

    def test_held_out_prices_reach_the_common_target(self):
        reference = json.loads(matched_accuracy.REFERENCE.read_text(encoding="utf-8"))["reference"]
        errors = {"smooth": [], "geometric": []}
        with (RESULTS / "held-out-prices.csv").open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                method = row["method"]
                self.assertEqual(int(row["paths"]), matched_accuracy.BUDGETS[method])
                self.assertEqual(int(row["run"]), 23000 + len(errors[method]))
                errors[method].append(float(row["price"]) - reference)
        for method, expected in (("smooth", 8.579255e-5), ("geometric", 7.779388e-5)):
            self.assertEqual(len(errors[method]), 32)
            rmse = math.sqrt(statistics.mean(x*x for x in errors[method]))
            self.assertAlmostEqual(rmse, expected, delta=1e-11)
            self.assertLess(rmse, matched_accuracy.TARGET)

    def test_paired_timing_requires_both_rmses_including_bias(self):
        def trial(name, method, n, run):
            return 4.0, 0.0, 0.25, 2.0 if method == "geometric" else 1.0

        with patch.object(matched_accuracy, "estimate", side_effect=trial) as estimate, \
             patch.object(matched_accuracy, "environment_metadata", return_value={}):
            record = matched_accuracy.run()
        pairs = record["pairs"]
        self.assertEqual(len(pairs), 32)
        self.assertEqual(estimate.call_count, 66)  # two warm-ups
        self.assertEqual([call.args[1] for call in estimate.call_args_list[2:6]],
                         ["smooth", "geometric", "geometric", "smooth"])
        self.assertNotIn("median_paired_ratio", record["summary"])
        compare = matched_accuracy.compare
        self.assertEqual(compare(pairs, 4.0, 1e-4)["median_paired_ratio"], 2.0)
        for method in ("geometric", "smooth"):
            with patch.dict(pairs[0][method], price=4.01):
                summary = compare(pairs, 4.0, 1e-4)
                self.assertGreater(summary["rmse"][method], 1e-4)
                self.assertNotIn("median_paired_ratio", summary)
                self.assertNotIn("median_seconds", summary)
