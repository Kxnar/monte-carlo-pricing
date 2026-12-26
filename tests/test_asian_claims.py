"""Independent checks of the variance predictions and monthly Heston bias."""
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from mcpricing.gbm import AsianPut, GBM
from mcpricing.scaling import predicted_gains

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [*sys.path, str(ROOT / "benchmarks")]):
    import heston_diagnostics as diagnostic


def gain_constants(h):
    """Independent principal-coordinate calculation for the zero-rate monthly put.

    Condition the twelve Brownian levels on their normalized average z. Evaluate
    the spread moments from eigenvalues rather than the matrix-power recurrence
    in the pricer. Returning the scaled gains keeps the h=0 limit finite.
    """
    dates = np.arange(1, 13)/12
    m = len(dates)
    covariance = np.minimum.outer(dates, dates)
    sd = math.sqrt(covariance.mean())
    loading = covariance.mean(axis=1)/sd
    eig, rotation = np.linalg.eigh(covariance-np.outer(loading, loading))

    def moments(z):
        offset = rotation.T @ ((loading-sd)*z-h*(dates-dates.mean())/2)
        raw, cumulants = [1.], []
        for j in range(1, 5):
            moment = np.sum(eig**j + j*offset**2*eig**(j-1))
            cumulants.append(math.factorial(j-1)*moment/(2*m**j))
            raw.append(sum(math.comb(j-1, i)*cumulants[i]*raw[j-1-i] for i in range(j)))
        return raw[1:]

    boundary = h*dates.mean()/(2*sd)

    def density(z):
        return math.exp(-z*z/2)/math.sqrt(2*math.pi)

    def integrand(z):
        log_g = h*sd*(z-boundary)
        g = math.exp(log_g)
        a, b, *_ = moments(z)
        y = -math.expm1(log_g)/h if h else -sd*z
        return density(z)*np.array([y, y*y, g*a, g*g*b, y*g*a])

    nodes, weights = np.polynomial.legendre.leggauss(80)
    half = (boundary+12)/2
    y, y2, j, j2, yj = half*sum(w*integrand(half*(x+1)-12) for x, w in zip(nodes, weights))
    var_y, var_j, cov = y2-y*y, j2-j*j, yj-y*j
    numerator = var_y-2*h*cov+h*h*var_j
    f = density(boundary)/sd
    _, q2, q3, q4 = moments(boundary)
    return numerator/np.array([var_j-cov**2/var_y, f*q3/3-h*(f*q2/2)**2,
                               (f/2)**2*(q4-q2**2)])


class AsianClaimTests(unittest.TestCase):
    def test_finite_volatility_predictions_on_all_six_rows(self):
        record = json.loads((ROOT / "results/scaling-law-v1/law-gbm.json").read_text(encoding="utf-8"))
        rows = record["rows"]
        self.assertEqual([r["model"]["volatility"] for r in rows], [.05, .1, .2, .4, .6, .8])
        contract = AsianPut(100., tuple(i/12 for i in range(1, 13)), 1.)
        limit = gain_constants(0.)
        np.testing.assert_allclose(limit, [58.11231, 985.99871, 13735.63525], rtol=1e-7)
        for row in rows:
            h = row["model"]["volatility"]
            powers = h**np.arange(2, 5)
            with self.subTest(volatility=h):
                predicted = np.array(predicted_gains(GBM(rate=0., volatility=h), contract).gains)
                np.testing.assert_allclose(predicted, gain_constants(h)/powers, rtol=3e-4)
                observed = np.array(row["simulated"])
                self.assertLess(np.max(abs(predicted/observed-1)), .10)
                if h == .8:
                    self.assertGreater(limit[2]/powers[2]/observed[2]-1, .93)

    def test_monthly_control_bias_cannot_be_removed_by_more_paths(self):
        record = json.loads((ROOT / "results/split-v1/variance.json").read_text(encoding="utf-8"))["C"]
        i = record["strikes"].index(100)
        slope = record["coefficients"][i][0][0]
        continuous = diagnostic.means([100])[0]
        self.assertAlmostEqual(continuous[1], record["known_parts"][i], delta=1e-10)
        for steps, expected in ((1, -7.4826e-4), (2, -1.9089e-4), (4, -4.7369e-5)):
            geometric, known = diagnostic.means([100], discrete=True, steps=steps)[0]-continuous
            # Subtract the split bias to cancel the unknown arithmetic expectation.
            self.assertAlmostEqual(known-slope*geometric, expected, delta=1e-8)
