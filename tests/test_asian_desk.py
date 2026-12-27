from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM

with patch.object(sys, "path", [*sys.path, str(Path(__file__).resolve().parents[1] / "benchmarks")]):
    import asian_desk as desk
    import run_asian_desk as run


class AsianDeskTests(unittest.TestCase):
    def test_future_prints_cannot_move_quote_or_fills(self):
        entry = 720
        path = 100 * np.exp(.07 * np.sin(np.arange(entry + 674) / 37))
        later = path.copy()
        later[entry + 24 * 10 + 1:] *= 1.3

        def quotes(x):
            monday = run.START + 30 * run.DAY
            with patch.object(run, "inputs", return_value=(x, {})), \
                    patch.object(run, "mondays", return_value=[monday]):
                return {trade.row["hedge"]: trade for trade in run.market((None, "dev", "BTC"))}

        a, b = quotes(path), quotes(later)
        for rule in desk.RULES:
            self.assertEqual(a[rule].row["premium"], b[rule].row["premium"])
            # Even the order *at* the first changed fill was fixed an hour earlier.
            np.testing.assert_array_equal(a[rule].units[:11], b[rule].units[:11])
            np.testing.assert_array_equal(a[rule].equity[:11], b[rule].equity[:11])
        self.assertNotEqual(a["daily"].row["net"], b["daily"].row["net"])

    def test_accounting_known_cashflows(self):
        # A flat path has no trading gains. All outflows can be read off the orders.
        path = np.full(674, 100.)
        for rule, trade in desk.evaluate(path, .6).items():
            r = trade.row
            turnover = 100 * np.abs(np.diff(np.r_[0, trade.units, 0])).sum()
            self.assertEqual(r["payoff"], 0)
            self.assertEqual(r["gain"], 0)
            self.assertAlmostEqual(r["funding"], -5 * 28 / 365)
            self.assertAlmostEqual(r["borrow"], 3 * trade.units.sum() / 365)
            self.assertAlmostEqual(r["net10"], r["premium"] * 1.1 - .0012 * turnover +
                                   r["funding"] + r["borrow"])
            self.assertAlmostEqual(sum(r[k] for k in desk.PARTS), r["net"])
            if rule == "none":
                self.assertEqual(turnover, 0)

    def test_short_hedge_sign_and_delayed_exit(self):
        path = np.full(674, 100.)
        path[2:] = 80.
        path[-1] = 81.
        trade = desk.evaluate(path, .6)["daily"]
        self.assertAlmostEqual(trade.row["payoff"], 20.)
        self.assertAlmostEqual(trade.row["gain"], -20 * trade.units[0] + trade.units[-1])
        self.assertEqual(trade.row["jump_steps"], 1)
        self.assertLess(trade.row["jump"], 0)

    def test_after_fixings_and_grid_accuracy(self):
        self.assertEqual(desk.mark(100, .6, 84, 405), (0., 0., 0.))
        self.assertEqual(desk.mark(80, .6, 112, 350), (12.5, 0., 0.))
        for step, fixed, sigma in ((0, 0, .3), (27, 0, 1.5), (51, 110, .55), (84, 280, .8)):
            times = tuple((i-step)/1460 for i in (28, 56, 84, 112) if i > step)
            ref = asian_put_reference(GBM(100, 0, volatility=sigma),
                                      AsianPut((400-fixed)/len(times), times, times[-1]))
            expected = np.array([ref.price, ref.delta, ref.gamma]) * len(times) / 4
            np.testing.assert_allclose(desk.mark(100, sigma, step, fixed), expected, atol=1e-9)

    def test_calendar_blocks_and_band(self):
        block = run.blocks(17, 8, draws=30)
        self.assertEqual(block.shape, (30, 17))
        np.testing.assert_array_equal(np.diff(block[:, :8], axis=1) % 17, 1)
        np.testing.assert_array_equal(desk.positions(np.array([-.5, -.49, -.4]), "band"),
                                      [-.5, -.5, -.4])

    def test_matched_gbm(self):
        stats = desk.simulation()
        for s in stats.values():
            self.assertLess(abs(s["mean"]), 4 * s["se"])
        self.assertGreater(stats[28]["sd"], stats[4]["sd"])
        self.assertGreater(stats[4]["sd"], stats[1]["sd"])
