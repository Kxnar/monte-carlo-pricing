"""Check the inline JavaScript against the installed package on identical shocks."""
from itertools import product
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing.asian import fit_control, geometric_put, price_asian
from mcpricing.conditioning import gbm_known_part, remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import AsianPut, GBM, path_summaries


# Exercise the actual browser functions in Node. Send the two normal streams
# back once so the package can replay both the pilot and the pricing run.
DRIVER = """
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const seed = 2026, pilot = seed ^ 0xa5a5a5a5;
function stream(key, n) {
  const draw = shocks(key);
  return Array.from({length:n}, () => Array.from(draw()));
}
const rows = cases.map(args => {
  const model = contract(...args);
  const beta = fit(model, shocks(pilot));
  const sim = simulation(model, shocks(seed), beta);
  const points = [];
  for (let i = 1; i <= 8192; i++) {
    sim.add();
    if ([32, 1024, 8192].includes(i)) points.push(sim.snapshot());
  }
  return {model, beta, points, reference: reference(model)};
});
console.log(JSON.stringify({rows, pilot:stream(pilot,pilotSize), pricing:stream(seed,8192)}));
"""


class DemoTests(unittest.TestCase):
    def test_black_scholes_grid(self):
        cases = list(product([80, 100, 120], [.1, .2, .8, 1.5], [.5, 1., 4.]))
        html = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
        code = html.split('<script id="pricing">')[1].split("</script>")[0]
        result = subprocess.run(["node", "-e", code + DRIVER], input=json.dumps(cases),
                                stdout=subprocess.PIPE, check=True, text=True)
        data = json.loads(result.stdout)
        pilot, pricing = np.array(data["pilot"]), np.array(data["pricing"])
        self.assertEqual(pilot.shape, (2048, 12))
        self.assertEqual(pricing.shape, (8192, 12))
        self.assertEqual(len(data["rows"]), len(cases))
        for (strike, vol, years), row in zip(cases, data["rows"]):
            with self.subTest(strike=strike, volatility=vol, maturity=years):
                model = GBM(rate=0., volatility=vol)
                put = AsianPut(strike, tuple(years*i/12 for i in range(1, 13)), years)
                known = gbm_known_part(model, put)
                self.assertAlmostEqual(row["model"]["known"], known, delta=1e-11)
                self.assertAlmostEqual(row["model"]["geometric"], geometric_put(model, put), delta=1e-11)
                self.assertAlmostEqual(row["reference"], asian_put_reference(model, put).price,
                                       delta=1e-10)
                with patch("mcpricing.asian.np.random.default_rng") as rng:
                    rng.return_value.standard_normal.return_value = pilot
                    fit = fit_control(model, put, pilot_paths=len(pilot), seed=1)
                self.assertAlmostEqual(row["beta"], fit.coefficient, delta=1e-10)
                paths = path_summaries(model, put.fixing_times, pricing)
                residual = remainder(strike, paths.arithmetic, paths.geometric)
                self.assertEqual([p["n"] for p in row["points"]], [32, 1024, 8192])
                for p in row["points"]:
                    n = p["n"]
                    with patch("mcpricing.asian.np.random.default_rng") as rng:
                        rng.return_value.standard_normal.return_value = pricing[:n]
                        plain = price_asian(model, put, n_paths=n, seed=2, block_size=n)
                        cv = price_asian(model, put, n_paths=n, seed=2, block_size=n,
                                         method="geometric_cv", control=fit)
                    self.assertEqual(p["hits"], np.count_nonzero(residual[:n]))
                    means = [plain.price, cv.price, known + residual[:n].mean()]
                    se = [plain.standard_error, cv.standard_error, residual[:n].std(ddof=1)/np.sqrt(n)]
                    np.testing.assert_allclose(p["means"], means, rtol=0, atol=1e-10)
                    np.testing.assert_allclose(p["se"], se, rtol=0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
