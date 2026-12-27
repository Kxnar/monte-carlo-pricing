"""Offline tests for the BTC study. No network or archived books needed."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

try:
    import scipy
    with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parents[1]/"benchmarks")]):
        import btc_surface
except ImportError:
    scipy = None

ROOT = Path(__file__).resolve().parents[1]


class SurfaceReportTests(unittest.TestCase):
    def test_chart_matches_study(self):
        report = json.loads((ROOT/"results/btc-surface-v1/checks.json").read_text())
        script = (ROOT/"demo/surface/surface.js").read_text(encoding="utf-8")
        charts = json.loads(script.split("const markets = ")[1].strip().removesuffix(";"))
        self.assertEqual([d["date"] for d in charts], ["2023-08-15", "2023-08-18"])
        self.assertEqual(len(report["days"]), len(charts))
        for data, chart in zip(report["days"], charts):
            for key in ("groups", "date", "asian", "validation", "flat_iv"):
                self.assertEqual(data[key], chart[key])
            self.assertLess(data["max_quantlib_gap"], 1e-10)
            self.assertTrue(all(c["violations"] == 0 for c in data["arbitrage"].values()))
            self.assertEqual(data["selected"], min(data["fits"], key=lambda f:f["loss"])["params"])
            self.assertEqual(len(chart["groups"]), 6)
            for group in chart["groups"]:
                self.assertGreaterEqual(group["n"], 5)
                self.assertEqual(set(group), {"n", "mae_pp"})
            for row in chart["slices"]:
                self.assertEqual(set(row), {"days", "expiry", "line"})
                self.assertEqual(len(row["line"]), 71)
            for score in data["validation"].values():
                self.assertGreaterEqual(score["n"], 8)
        for trial in report["recovery"]["trials"]:
            self.assertLess(trial["max_relative_error"], .11 if trial["seed"] else 1e-7)


@unittest.skipUnless(scipy, "optional surface dependencies")
class SurfaceTests(unittest.TestCase):
    def test_published_mesh_uses_only_the_fitted_model(self):
        from btc_surface import surface
        report = json.loads((ROOT/"results/btc-surface-v1/checks.json").read_text())
        script = (ROOT/"demo/surface/surface.js").read_text(encoding="utf-8")
        charts = json.loads(script.split("const markets = ")[1].strip().removesuffix(";"))
        for data, chart in zip(report["days"], charts, strict=True):
            self.assertEqual(set(chart), {"date", "groups", "slices", "validation", "asian", "flat_iv"})
            for score in chart["validation"].values():
                self.assertEqual(set(score), {"n", "inside", "rmse_pp"})
            # Published tenors are rounded to .001 day and IVs to .001 point.
            terms = np.array([r["days"] for r in chart["slices"]])/365
            _, fitted = surface(data["selected"], terms)
            np.testing.assert_allclose(fitted, [r["line"] for r in chart["slices"]], atol=.003)

    def test_holdout_cannot_change_forward(self):
        from btc_surface import black, chain
        books = []
        for k in range(88, 113, 2):
            for side in ("C", "P"):
                intrinsic = max((100-k) if side == "C" else (k-100), 0)
                mid = intrinsic + 100*black(np.log(k/100), (45-4/24)/365, .45)
                books.append(dict(date="2023-08-15", hour="12", symbol=f"BTC-230929-{k}-{side}",
                                  best_bid_price=mid-.01, best_ask_price=mid+.01,
                                  best_bid_qty=1, best_ask_qty=1))
        def training():
            x, t, held, band, counts = chain(books, "2023-08-15")
            return x[~held], band[:, ~held]
        x, vol = training()
        self.assertEqual(len(x), 10)
        np.testing.assert_allclose(vol[1], .45)
        for row in books:
            if int(row["symbol"].split("-")[2]) in (92, 100, 108):
                row["best_bid_price"] = 0
        new_x, new_vol = training()
        np.testing.assert_array_equal(x, new_x)
        np.testing.assert_array_equal(vol, new_vol)

    def test_prices_and_inversion(self):
        from btc_surface import Premium, black, implied
        from mcpricing.gbm import AsianPut
        from mcpricing.heston import Heston, heston_geometric_put
        x = np.array([-.2, 0., .15])
        t = np.array([.05, .2, .75])
        params = [.2, 9, .15, 4, -.1]
        p = Premium(x, t)(params)
        np.testing.assert_allclose(black(x, t, implied(x, t, p)), p, atol=1e-12)
        for i, (strike, term) in enumerate(zip(np.exp(x), t)):
            put = AsianPut(strike, (term,), term)
            ref = heston_geometric_put(Heston(1, 0, 0, *params), put).price
            self.assertAlmostEqual(p[i], ref-max(strike-1, 0), delta=1e-9)

    def test_recover_known_model(self):
        from btc_surface import Premium, calibrate
        x = np.tile(np.linspace(-.15, .15, 7), 3)
        t = np.repeat([.08, .25, .85], 7)
        truth = [.14, 2.3, .23, .7, -.3]
        vols = Premium(x, t).vols(truth)
        _, p = calibrate(x, t, [vols-.01, vols, vols+.01])
        np.testing.assert_allclose(p, truth, rtol=1e-5)
