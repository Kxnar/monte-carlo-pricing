"""Check the published target table against individual runs, including misses."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "frontier-v1"


class FrontierTests(unittest.TestCase):
    def test_only_measured_budgets_can_meet_a_target(self):
        report = subprocess.check_output(
            [sys.executable, "benchmarks/frontier.py", "targets", "--output", str(RESULTS)],
            cwd=ROOT, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        self.assertIn(report.strip(), (RESULTS / "FINDINGS.md").read_text(encoding="utf-8"))
        lines = report.splitlines()[2:]
        self.assertEqual(len(lines), 24)
        methods = ("plain", "geometric", "three", "split", "smooth", "rqmc", "recursion")
        for line in lines:
            name, target, *times = [cell.strip() for cell in line.strip("|").split("|")]
            data = json.loads((RESULTS / f"frontier-{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(len(times), len(methods))
            for method, cell in zip(methods, times):
                with self.subTest(name=name, target=target, method=method):
                    rows = [r for r in data["rows"] if r[0] == method]
                    expected = "—"
                    for budget in sorted({r[1] for r in rows}):
                        runs = [r for r in rows if r[1] == budget]
                        mse = statistics.mean((r[3] - data["reference"])**2 for r in runs)
                        if math.sqrt(mse) <= float(target):
                            expected = f"{statistics.median(r[6] for r in runs):.3g}"
                            break
                    self.assertEqual(cell, expected)
