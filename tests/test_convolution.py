import json
import math
from pathlib import Path
import unittest
import numpy as np

from mcpricing.asian import geometric_put
from mcpricing.convolution import _solve, asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.workbench import _decode_asian, asian_cases


def black_put(spot, strike, rate, dividend, volatility, maturity):
    cdf = lambda x: 0.5*math.erfc(-x/math.sqrt(2))
    sd = volatility*math.sqrt(maturity)
    d1 = (math.log(spot/strike)+(rate-dividend)*maturity)/sd+0.5*sd
    return (strike*math.exp(-rate*maturity)*cdf(sd-d1)
            - spot*math.exp(-dividend*maturity)*cdf(-d1))


class ConvolutionReferenceTests(unittest.TestCase):
    def test_published_prices(self):
        """Cerny and Kyriakou (2011), Tables 3 and 4: calls quoted to 1e-7.

        Their average has n+1 terms including today's spot. Removing the known
        term gives an ordinary n-fixing contract with an adjusted strike.
        """
        cases = [(.0367, .17801, 12, {90: 11.9049157, 100: 4.8819616, 110: 1.3630380}),
                 (.0367, .17801, 50, {90: 11.9329382, 100: 4.9372028, 110: 1.4025155}),
                 (.1, .1, 50, {80: 22.7771749, 100: 5.2489927, 120: 0.0264092}),
                 (.1, .5, 50, {80: 24.8242581, 100: 13.1580456, 120: 6.3719536})]
        for rate, volatility, n, prices in cases:
            times = tuple((i+1)/n for i in range(n-1))+(1.0,)
            for strike, published in prices.items():
                adjusted = ((n+1)*strike-100)/n
                put = asian_put_reference(GBM(100., rate, 0., volatility), AsianPut(adjusted, times, 1.0))
                forward = 100*sum(math.exp(rate*t) for t in times)/n
                call = n/(n+1)*(put.price+math.exp(-rate)*(forward-adjusted))
                with self.subTest(volatility=volatility, n=n, strike=strike):
                    self.assertAlmostEqual(call, published, delta=1.01e-7)

    def test_one_fixing_is_black_scholes(self):
        model = GBM(100., .03, .01, .25)
        result = asian_put_reference(model, AsianPut(105., (.75,), .75))
        self.assertAlmostEqual(result.price, black_put(100., 105., .03, .01, .25, .75), delta=1e-13)

    def test_two_fixings_against_opposite_conditioning(self):
        """Condition on the first return instead of the last: a different integral."""
        model, contract = GBM(100., -.01, .02, .4), AsianPut(97., (.3, 1.1), 1.1)
        t1, dt = .3, .8
        z = np.linspace(-12, 12, 40001)
        first = 100*np.exp((-.03-.08)*t1+.4*math.sqrt(t1)*z)
        strikes = 2*97-first                      # the second fixing must finish below this
        inner = np.zeros_like(z)
        for i in np.flatnonzero(strikes > 1e-12):
            inner[i] = math.exp(-.01*dt)*black_put(first[i], strikes[i], -.01, .02, .4, dt)
        # black_put discounts over dt; undo it, then discount over the whole life.
        weights = np.exp(-.5*z*z)/math.sqrt(2*math.pi)*(z[1]-z[0])
        expected = .5*math.exp(.01*1.1)*float(np.dot(weights, inner))
        self.assertAlmostEqual(asian_put_reference(model, contract).price, expected, delta=1e-6)

    def test_saved_quantlib_runs(self):
        path = Path(__file__).parents[1]/"results/workbench-final-v3/A-reference-runs.json"
        if not path.exists():
            self.skipTest("recorded results are not part of this checkout")
        runs = json.loads(path.read_text())
        for case in asian_cases():
            rows = [r for r in runs if r["case_id"] == case["case_id"]]
            mean = sum(r["estimate"] for r in rows)/len(rows)
            error = math.sqrt(sum(r["standard_error"]**2 for r in rows))/len(rows)
            result = asian_put_reference(*_decode_asian(case))
            with self.subTest(case=case["case_id"]):
                self.assertLess(abs(mean-result.price), 4*error+1e-9)

    def test_greeks(self):
        model, contract = _decode_asian(asian_cases()[4])
        base = asian_put_reference(model, contract)
        price = lambda m, k=contract.strike: _solve(m, AsianPut(k, contract.fixing_times, contract.maturity), 4., 10.)["price"]
        vol = lambda h: price(GBM(model.spot, model.rate, model.dividend, model.volatility+h))
        spot = lambda h: price(GBM(model.spot+h, model.rate, model.dividend, model.volatility))
        self.assertAlmostEqual(base.vega, (vol(1e-4)-vol(-1e-4))/2e-4, delta=1e-5)
        self.assertAlmostEqual(base.delta, (spot(1e-3)-spot(-1e-3))/2e-3, delta=1e-8)
        self.assertAlmostEqual(base.gamma, (spot(1e-2)-2*spot(0)+spot(-1e-2))/1e-4, delta=1e-6)
        # The price is homogeneous of degree one in (spot, strike).
        strike_slope = (price(model, contract.strike+1e-3)-price(model, contract.strike-1e-3))/2e-3
        self.assertAlmostEqual(base.price, model.spot*base.delta+contract.strike*strike_slope, delta=1e-7)

    def test_convergence_and_diagnostics(self):
        for case in asian_cases():
            model, contract = _decode_asian(case)
            result = asian_put_reference(model, contract)
            with self.subTest(case=case["case_id"]):
                self.assertLess(result.refinement, 1e-11)
                self.assertLess(result.mass_error, 1e-12)
                self.assertLess(result.forward_error, 1e-12)
                # The arithmetic average is at least the geometric one.
                self.assertLessEqual(result.price, geometric_put(model, contract)+1e-12)

    def test_wide_intervals(self):
        """With a standard deviation of 7 per interval the logarithm's branch points limit the step."""
        model, contract = GBM(volatility=1., rate=0.), AsianPut(100., (50., 100.), 100.)
        reference = asian_put_reference(model, contract, points_per_sd=30.)
        result = asian_put_reference(model, contract)
        for name in ("price", "delta", "gamma", "vega"):
            self.assertAlmostEqual(getattr(result, name), getattr(reference, name), delta=1e-11, msg=name)

    def test_rejects_coarse_settings(self):
        with self.assertRaises(ValueError):
            asian_put_reference(GBM(), AsianPut(100., (.5, 1.), 1.), points_per_sd=.5)


if __name__ == "__main__":
    unittest.main()
