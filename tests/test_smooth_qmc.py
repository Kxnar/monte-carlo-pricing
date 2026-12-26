import json
import math
from pathlib import Path
import unittest
import numpy as np

from mcpricing.conditioning import gbm_known_part, smoothed_remainder
from mcpricing.convolution import asian_put_reference
from mcpricing.gbm import GBM, AsianPut
from mcpricing.heston import Heston
from mcpricing.heston_paths import return_moments
from mcpricing.qmc import CONSTRUCTIONS, brownian_matrix, randomised_means
from mcpricing.smooth_qmc import (complement_matrix, gbm_remainder, heston_remainder, interleave,
                                  price_asian_smooth_rqmc, reflect, widen)

MONTHLY = tuple(i/12 for i in range(1, 13))
UNEVEN = (.02, .09, .31, .4, .85, 1.)
FANG = Heston(rate=0., v0=.0175, kappa=1.5768, theta=.0398, xi=.5751, rho=-.5711)
ANDERSEN = Heston(rate=0., v0=.04, kappa=.5, theta=.04, xi=1., rho=-.9)
REFERENCES = Path(__file__).resolve().parents[1]/"results"/"heston-reference-v1"


def direction(sds):
    u = np.arange(len(sds), 0, -1)*np.asarray(sds)
    return u/np.sqrt(u @ u)


class ComplementTests(unittest.TestCase):
    def test_reflection_is_an_isometry_onto_the_complement(self):
        rng = np.random.default_rng(1)
        u = np.abs(rng.standard_normal((6, 40)))
        u /= np.sqrt((u*u).sum(axis=0))
        a, b = rng.standard_normal((2, 5, 40))
        na, nb = reflect(u, a), reflect(u, b)
        np.testing.assert_allclose((u*na).sum(axis=0), 0, atol=1e-14)
        np.testing.assert_allclose((na*nb).sum(axis=0), (a*b).sum(axis=0), atol=1e-13)
        np.testing.assert_allclose(reflect(u[:, :1], a), np.column_stack(
            [reflect(u[:, :1], a[:, [i]]) for i in range(40)]), atol=1e-14)

    def test_constructions_span_the_complement(self):
        for times in (MONTHLY, UNEVEN):
            sds = .3*np.sqrt(np.diff(times, prepend=0.))
            u, m = direction(sds), len(times)
            for construction in CONSTRUCTIONS:
                Q = complement_matrix(times, sds, construction)
                np.testing.assert_allclose(Q.T @ Q, np.eye(m-1), atol=1e-12)
                np.testing.assert_allclose(u @ Q, 0, atol=1e-12)

    def test_order_of_the_coordinates(self):
        sds = np.sqrt(np.diff(UNEVEN, prepend=0.))
        paths = {c: np.cumsum(sds[:, None]*complement_matrix(UNEVEN, sds, c), axis=0) for c in CONSTRUCTIONS}
        # Forward: fixing j needs the first j coordinates only.
        np.testing.assert_allclose(np.triu(paths["increments"][:-1], 1), 0, atol=1e-14)
        # Bridge: the last fixing needs the first coordinate only.
        np.testing.assert_allclose(paths["bridge"][-1, 1:], 0, atol=1e-14)
        # PCA: orthogonal columns, largest first, whose squares add up to the whole spread.
        gram = paths["pca"].T @ paths["pca"]
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1e-14)
        self.assertTrue(np.all(np.diff(np.diag(gram)) <= 1e-15))
        for B in paths.values():
            self.assertAlmostEqual((B*B).sum(), np.trace(gram), delta=1e-13)

    def test_one_coordinate_less_gives_the_same_law(self):
        # Full normals projected inside smoothed_remainder against m - 1 normals: same values
        # path by path once y is read off the full normals.
        model, rng = GBM(volatility=.4), np.random.default_rng(2)
        sds = .4*np.sqrt(np.diff(UNEVEN, prepend=0.))
        full = rng.standard_normal((6, 500))
        means = np.broadcast_to(((.03-.08)*np.diff(UNEVEN, prepend=0.))[:, None], full.shape)
        expected = math.exp(-.03)*smoothed_remainder(100., 105., means, np.broadcast_to(sds[:, None], full.shape), full)
        for construction in CONSTRUCTIONS:
            y = complement_matrix(UNEVEN, sds, construction).T @ full
            values = gbm_remainder(model, UNEVEN, (105.,), construction, widened=0)[1](y.T)[0]
            np.testing.assert_allclose(values, expected, rtol=1e-9, atol=1e-15)

    def test_interleaving_uses_every_coordinate_once(self):
        for sizes in ((12, 11), (48, 11), (2, 1)):
            for order in ("variance first", "returns first", "interleaved"):
                self.assertEqual(sorted(np.concatenate(interleave(*sizes, order))), list(range(sum(sizes))))
        first, second = interleave(12, 11, "interleaved")
        self.assertEqual((first[0], second[0], first[1], first[-1]), (0, 1, 2, 22))
        with self.assertRaises(ValueError):
            interleave(2, 1, "random")


class EstimatorTests(unittest.TestCase):
    def test_widening_keeps_expectations(self):
        # Gauss-Hermite: the weighted mean of z^4 and of exp(z) under the wider normal.
        z, w = np.polynomial.hermite_e.hermegauss(80)
        w = w/w.sum()
        y, ratio = widen(z[None], 1, 1.3)
        for f, exact in ((lambda x: x**4, 3), (np.exp, math.exp(.5)), (np.ones_like, 1)):
            self.assertAlmostEqual(float(w @ (ratio*f(y[0]))), exact, delta=1e-8)
        kept, one = widen(z[None], 0, 1.3)
        np.testing.assert_array_equal(kept, z[None])
        np.testing.assert_array_equal(one, np.ones(80))

    def test_gbm_against_the_reference(self):
        for model, contract in ((GBM(), AsianPut(100., MONTHLY, 1.)), (GBM(volatility=.4), AsianPut(95., UNEVEN, 1.))):
            exact = asian_put_reference(model, contract).price
            result = price_asian_smooth_rqmc(model, contract, 1024, 16, 3)
            self.assertLess(result.standard_error, 1e-3*(exact-gbm_known_part(model, contract)))
            self.assertLess(abs(result.price-exact)/result.standard_error, 5)

    def test_heston_reflection_matches_the_projected_estimator(self):
        # The same variance paths and any y: reflecting y and projecting full normals agree in mean.
        rng = np.random.default_rng(4)
        for model in (FANG, ANDERSEN):
            for order in ("variance first", "interleaved"):
                dimension, integrand = heston_remainder(model, MONTHLY, (90., 100.), order=order)
                self.assertEqual(dimension, 23)
                ours = np.array(integrand(rng.standard_normal((60000, dimension))))
                means, sds = (np.array(x)[:, 0] for x in zip(*return_moments(model, MONTHLY, (1,), 60000, rng, "qe")))
                normals = rng.standard_normal(means.shape)
                for k, strike in enumerate((90., 100.)):
                    direct = smoothed_remainder(100., strike, means, sds, normals)
                    error = math.sqrt((ours[k].var()+direct.var())/60000)
                    self.assertLess(abs(ours[k].mean()-direct.mean())/error, 4)

    def test_heston_estimate_near_the_recorded_price(self):
        for case, model in (("B", FANG), ("C", ANDERSEN)):
            record = json.loads((REFERENCES/f"case-{case}.json").read_text(encoding="utf-8"))
            exact = record["prices"][record["strikes"].index(100.)]
            result = price_asian_smooth_rqmc(model, AsianPut(100., MONTHLY, 1.), 1024, 16, 5)
            self.assertLess(result.standard_error, 3e-5)
            self.assertLess(abs(result.price-exact), 5*result.standard_error+2e-5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            price_asian_smooth_rqmc(GBM(), AsianPut(100., (1.,), 1.), 64, 8, 1)
        with self.assertRaises(ValueError):
            complement_matrix(MONTHLY, np.ones(12), "cholesky")


class SuppliedNormalsTests(unittest.TestCase):
    def test_supplied_normals_reproduce_the_random_stream(self):
        for scheme in ("euler", "qe"):
            for steps in ((1,), (4, 2, 1)):
                drawn = list(return_moments(ANDERSEN, UNEVEN, steps, 50, np.random.default_rng(6), scheme))
                normals = np.random.default_rng(6).standard_normal((6, steps[0], 50))
                given = list(return_moments(ANDERSEN, UNEVEN, steps, 50, None, scheme, normals))
                np.testing.assert_array_equal(drawn, given)
        with self.assertRaises(ValueError):
            list(return_moments(ANDERSEN, UNEVEN, (1,), 50, None, "exact", np.zeros((6, 1, 50))))
        with self.assertRaises(ValueError):
            list(return_moments(ANDERSEN, UNEVEN, (2,), 50, None, "qe", np.zeros((6, 1, 50))))


if __name__ == "__main__":
    unittest.main()
