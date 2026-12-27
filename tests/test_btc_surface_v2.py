"""Offline checks on the ten-day report, solver and jump pricing."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAYS = json.loads((ROOT/"results/btc-surface-v2/checks.json").read_text())["days"]
SCRIPT = (ROOT/"demo/surface/models.js").read_text(encoding="utf-8")
CHARTS = json.loads(SCRIPT.split("const markets = ")[1].strip().removesuffix(";"))

try:
    import scipy
except ImportError:
    scipy = None
else:
    with patch.object(sys, "path", [*sys.path, str(ROOT)]):
        from benchmarks import btc_models as m
        from benchmarks import btc_surface_v2 as study


class SurfaceEvidence(unittest.TestCase):
    def test_publication_fields_and_overnight_pairs(self):
        self.assertEqual(len(DAYS), 10)
        self.assertEqual(sum(d["held"] for d in DAYS), 169)
        for i, (day, chart) in enumerate(zip(DAYS, CHARTS, strict=True)):
            self.assertEqual(set(chart), {"date", "range_pct", "days", "mesh", "train",
                                          "validation", "previous", "asian"})
            for key in ("date", "train", "validation", "previous", "asian"):
                self.assertEqual(chart[key], day[key])
            self.assertEqual(set(chart["mesh"]), {"svi", "heston", "bates"})
            self.assertTrue(np.all(np.diff(chart["days"]) > 0))
            for matrix in chart["mesh"].values():
                self.assertEqual(np.shape(matrix), (25, 41))
                self.assertTrue(np.all(np.array(matrix) > 0))
            self.assertEqual(day["previous"] is None, i % 2 == 0)
            if i % 2:
                gap = np.datetime64(day["date"])-np.datetime64(DAYS[i-1]["date"])
                self.assertEqual(gap, np.timedelta64(1, "D"))
            for table in (day["validation"], day["previous"] or {}):
                for row in table.values():
                    self.assertEqual(set(row), {"n", "rmse_pp", "inside"})
                    self.assertEqual(row["n"], day["held"])
                    self.assertGreaterEqual(row["n"], 8)
            self.assertLess(max(day["quantlib_gap"].values()), 1e-7)
            for key in ("heston", "bates", "svi"):
                self.assertEqual(sum(day["grid"][key].values()), 0)

    def test_frozen_decision(self):
        for field, expected in [("validation", [0, 2, 3, 7, 0, 4]), ("previous", [0, 1, 0, 1, 0, 0])]:
            for name, count in zip(["flat", "quadratic", "linear", "svi", "heston", "bates"], expected):
                rows = [d[field][name] for d in DAYS if d[field]]
                passes = sum(v["rmse_pp"] <= 3 and 2*v["inside"] >= v["n"] >= 8 for v in rows)
                self.assertEqual(passes, count)


@unittest.skipUnless(scipy, "requires the reference dependencies")
class Pricing(unittest.TestCase):
    params = [.16, 2., .25, .8, -.45, 2.4, -.08, .13]

    def test_chart_reprices_selected_models(self):
        self.assertEqual(tuple(d["date"] for d in DAYS), study.DATES)
        for day, chart in zip(DAYS, CHARTS):
            for name, engine in [("heston", m.v1.Premium), ("bates", m.Bates)]:
                p = min(day["fits"][name], key=lambda r: r["loss"])["params"]
                x = np.tile(np.linspace(-.2, .2, 41), 25)
                t = np.repeat(np.array(chart["days"])/365, 41)
                iv = engine(x, t).vols(p).reshape(25, 41)
                np.testing.assert_allclose(iv*100, chart["mesh"][name], atol=.01)

    def test_svi_calendar_and_density(self):
        terms = np.array([.08, .25, .75])
        x = np.tile(np.linspace(-.25, .25, 13), 3)
        t = np.repeat(terms, 13)
        v = np.sqrt(m.svi(x, t, [.4, .18, -.25, .02, .2])[0]/t)
        params = m.fit_svi(x, t, np.array([v-.005, v, v+.005]))
        last = 0
        for u, p in zip(terms, params):
            w, g = m.svi(np.linspace(-.35, .35, 501), u, p)
            self.assertTrue(np.all(w > last) and np.all(g >= 0))
            fitted = np.sqrt(m.svi(x[t == u], u, p)[0]/u)
            np.testing.assert_allclose(fitted, v[t == u], atol=.001)
            last = w

    def test_zero_jump_limit_and_asian(self):
        from mcpricing.gbm import AsianPut
        from mcpricing.heston import Heston, heston_geometric_put
        from mcpricing.split_greeks import price_with_greeks
        times = np.arange(1, 5)*7/365
        x = np.array([-.1, 0., .12, .2])
        h = self.params[:5]
        p = h+[0., -.1, .2]
        np.testing.assert_allclose(m.Bates(x, times)(p), m.v1.Premium(x, times)(h), atol=1e-12)
        model = Heston(100, 0, 0, *h)
        put = AsianPut(100, tuple(times), times[-1])
        reference = heston_geometric_put(model, put)
        self.assertAlmostEqual(m.geometric_put(p, times), reference.price, delta=1e-9)
        split = price_with_greeks(model, put, n_paths=16384, steps=64, seed=123, backend="numpy")
        run = m.asian(p, paths=16384)[0]
        self.assertLess(abs(run["price"]-split.price), 5*(run["se"]+split.standard_errors[0]))

    def test_jump_martingale_and_quantlib(self):
        try:
            import QuantLib
        except ImportError:
            self.skipTest("requires QuantLib")
        np.testing.assert_allclose(m.jump_exponent(np.array([0., 1.]), *self.params[5:]), 0.)
        x = np.array([-.22, -.04, 0., .04, .22])
        t = np.array([.03, .1, .25, .4, .88])
        prices = m.quantlib_bates(x, t, self.params)
        np.testing.assert_allclose(m.Bates(x, t)(self.params), prices, atol=1e-9, rtol=0.)
        self.assertAlmostEqual(m.geometric_put(self.params, [t[2]]), 100*prices[2], delta=1e-8)
        trial = study.recovery()["trials"][0]
        self.assertLess(trial["max_relative_error"], 1e-5)
