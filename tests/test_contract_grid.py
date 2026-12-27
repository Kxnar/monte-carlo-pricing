"""Check the contract grid against its prespecified budget and reporting rules."""
import io
import math
from pathlib import Path
import statistics
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from mcpricing.qmc import fit_rqmc_control, price_asian_rqmc

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/"results/contract-grid-v1"
with patch.object(sys, "path", [*sys.path, str(ROOT/"benchmarks")]):
    import contract_grid as grid
    import contract_grid_report as report


class ContractGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = report.read(FOLDER/"runs.json.xz")

    def test_sobol_control_matches_package_fit_and_price(self):
        # The benchmark shares the full path construction with the split and
        # omits unused Greek calculations. Check it against the public API.
        _, _, model, put = list(grid.cases())[23]
        fit = fit_rqmc_control(model, put, n_points=256, n_randomisations=32, seed=2040)
        slope = grid.sample(model, put, "Sobol", 1024, 2040, fit=True)
        self.assertAlmostEqual(slope, fit.coefficient, delta=1e-10)
        result = price_asian_rqmc(model, put, 256, 4, 2041, "pca", control=fit)
        actual = grid.sample(model, put, "Sobol", 1024, 2041, slope=slope)
        self.assertAlmostEqual(actual, result.price, delta=1e-10)

    def test_all_contracts_and_first_passing_pilot_budgets(self):
        self.assertEqual(len(self.records), 48+8+6)
        self.assertEqual(len({c["name"] for c in self.records}), len(self.records))
        for case, (name, target, model, put) in zip(self.records, grid.cases(), strict=True):
            self.assertEqual(case["name"], name)
            self.assertEqual(case["target"], target)
            self.assertEqual(tuple(case["put"]["fixing_times"]), put.fixing_times)
            self.assertEqual(case["put"]["strike"], put.strike)
            self.assertEqual(case["model"], vars(model))
            self.assertLessEqual(case["change"], target/100)
            self.assertEqual(list(case["methods"]), list(grid.METHODS if "-" not in name else grid.METHODS[:2]))

            def meets(rows):
                return statistics.mean((row[0]-case["reference"])**2 for row in rows) <= target**2

            for method, run in case["methods"].items():
                with self.subTest(case=name, method=method):
                    pilots, held = run["pilots"], run["holdout"]
                    self.assertTrue(1 <= len(pilots) <= 20)
                    self.assertTrue(all(len(rows) == 32 for rows in pilots))
                    self.assertFalse(any(map(meets, pilots[:-1])))
                    self.assertEqual(len(held), 64 if meets(pilots[-1]) else 0)
                    if not held:
                        self.assertEqual(len(pilots), 20)
                    self.assertEqual(len(run["fits"]), {"MC": 1, "Sobol": len(pilots)}.get(method, 0))
                    for rows in [*pilots, held, run["fits"]]:
                        self.assertTrue(all(math.isfinite(v) and ns > 0 and 0 <= load <= 2.5 for v, ns, load in rows))
                    self.assertEqual(report.passed(case, method), bool(held) and meets(held))

    def test_failed_methods_cannot_win_a_paired_comparison(self):
        def run(price, times):
            return {"holdout": [(price, n, 1.) for n in times]}

        case = dict(target=.1, reference=1., methods={
            "split": run(1., [1, 2, 10]), "MC": run(1., [2, 8, 10]), "Sobol": run(2., [1, 1, 1])})
        pair = "Best vs MC split"
        self.assertEqual(report.comparison(case, pair), (2., "MC"))
        case["methods"]["Sobol"] = run(1., [1, 1, 1])
        self.assertEqual(report.comparison(case, pair), (.5, "Sobol"))
        case["methods"]["split"] = run(2., [1, 1, 1])
        self.assertIsNone(report.comparison(case, pair))

    def test_published_tables(self):
        with redirect_stdout(io.StringIO()) as output:
            report.table(self.records)
        self.assertIn(output.getvalue().strip(), (FOLDER/"FINDINGS.md").read_text(encoding="utf-8"))
