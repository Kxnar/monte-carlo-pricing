"""Replay Philox draws through independent numerical checks of both kernels."""

import math
from statistics import NormalDist
import unittest
from unittest.mock import Mock

import numpy as np

from mcpricing import native
from mcpricing.barrier import DownAndOutPut, _final_step_values, _oss_propagate, barrier_put_reference
from mcpricing.barrier_gamma import paired_observations
from mcpricing.cycle_gamma import estimate_spot_gamma
from mcpricing.gbm import GBM


def words(seed, path):
    from mcpricing import _native
    for block in range(1 << 32):
        yield from _native.philox4x32_10(path, 0, block, 0, seed % 2**32, seed >> 32)


def uniform(stream):
    return (next(stream) * 2**20 + (next(stream) >> 12) + .5) / 2**52


def walk(seed, path, steps, mu, s):
    """Return all moves, even after the payoff band has closed."""
    stream = words(seed, path)
    while steps:
        length, remainder = divmod(next(stream) * steps, 2**32)
        if remainder < 2**32 % steps:
            continue
        length += 1
        z = NormalDist().inv_cdf(uniform(stream))
        yield length, length * mu + s * math.sqrt(length) * z
        steps -= length


@unittest.skipUnless(native.available(), "requires the optional native extension")
class CycleGammaTests(unittest.TestCase):
    model = GBM(100., .04, .015, .28)
    seed = 2**50 + 304
    methods = ("cycles", "integrated", "survival")

    @staticmethod
    def put(m):
        return DownAndOutPut(108., 91., tuple(j/m for j in range(1, m+1)), 1.)

    def test_deterministic(self):
        put = self.put(1)
        ref = barrier_put_reference(self.model, put)
        for method in self.methods:
            result = estimate_spot_gamma(self.model, put, n_paths=900, seed=self.seed, method=method)
            self.assertAlmostEqual(result.gamma, ref.gamma, delta=1e-14)
            self.assertEqual((result.gamma_se, result.transitions, result.independent_samples), (0, 0, 0))

    def test_cycle_contributions_against_integrating_the_discarded_return(self):
        # Numerically integrate the original first-shock estimator over Y < 0.
        # Construct a full walk with all losses first to realize its minimum.
        n, m = 256, 16
        model, put = self.model, self.put(m)
        mu = (model.rate - model.dividend - .5 * model.volatility**2) / m
        s = model.volatility / math.sqrt(m)
        nodes, weights = np.polynomial.legendre.leggauss(128)
        rows, probabilities, sample_ids = [], [], []
        ordinary = []
        for i in range(n):
            moves = list(walk(self.seed, i, m-1, mu, s))
            negative = [j for j, (_, y) in enumerate(moves) if y < 0.]
            chosen = max(negative, key=lambda j: moves[j][0]) if negative else None
            y = np.array([y for _, y in moves] + [0.] * (m-1-len(moves)))
            ordinary.append(np.sort(y))
            if chosen is None:
                rows.append(np.sort(y))
                probabilities.append(1.)
                sample_ids.append(i)
                continue
            length = moves[chosen][0]
            end = -math.sqrt(length) * mu / s
            z = (end + 12.) * (nodes + 1.) / 2. - 12.
            density = np.exp(-.5 * z**2) / (math.sqrt(2*math.pi) * NormalDist().cdf(end))
            values = np.tile(y, (len(z), 1))
            values[:, chosen] = length*mu + s*math.sqrt(length)*z
            rows.extend(np.sort(values, axis=1))
            probabilities.extend(weights * density * (end + 12.) / 2.)
            sample_ids.extend([i] * len(z))

        def gamma(moves):
            normals = np.column_stack((np.zeros(len(moves)), (np.asarray(moves) - mu) / s))
            return paired_observations(model, put, normals)[1][2]

        conditional = np.bincount(sample_ids, weights=gamma(rows) * probabilities)
        for method, expected in (("cycles", gamma(ordinary)), ("integrated", conditional)):
            result = estimate_spot_gamma(model, put, n_paths=n, seed=self.seed, method=method)
            self.assertAlmostEqual(result.gamma, expected.mean(), delta=1e-13)
            self.assertAlmostEqual(result.gamma_se, expected.std(ddof=1)/math.sqrt(n), delta=1e-13)
            self.assertEqual(result.transitions, result.integer_choices)
            self.assertEqual(result.random_words, 3 * result.transitions)
            self.assertLess(result.transitions, len(ordinary) * (m - 1))

    def test_survival_against_fixed_uniform_delta_differences(self):
        n, m = 512, 32
        put = self.put(m)
        uniforms = np.empty((n, m-1))
        for i in range(n):
            stream = words(self.seed, i)
            uniforms[i] = [uniform(stream) for _ in range(m-1)]

        def delta(bump):
            model = GBM(100. + bump, .04, .015, .28)
            rng = Mock()
            rng.random.side_effect = iter(uniforms.T)
            x, dx, _, weight, dw, _ = _oss_propagate(model, put, m-1, n, rng)
            h, hx, *_ = _final_step_values(model, put, x)
            return math.exp(-model.rate) * weight * (hx * dx + h * dw)

        h = .001
        expected = (delta(-2*h) - 8*delta(-h) + 8*delta(h) - delta(2*h)) / (12*h)
        result = estimate_spot_gamma(self.model, put, n_paths=n, seed=self.seed, method="survival")
        self.assertAlmostEqual(result.gamma, expected.mean(), delta=1e-10)
        self.assertAlmostEqual(result.gamma_se, expected.std(ddof=1)/math.sqrt(n), delta=1e-10)
        self.assertEqual(result.transitions, n * (m - 1))
        self.assertEqual(result.integer_choices, 0)
        self.assertEqual(result.random_words, 2 * n * (m - 1))

    def test_against_forward_quadrature(self):
        for m in (2, 19, 64):
            put = self.put(m)
            ref = barrier_put_reference(self.model, put)
            for method in self.methods:
                result = estimate_spot_gamma(self.model, put, n_paths=32768, seed=m, method=method)
                self.assertLess(abs(result.gamma - ref.gamma), 5 * result.gamma_se)
                self.assertEqual(result.independent_samples, 32768)

    def test_validation(self):
        irregular = DownAndOutPut(108., 91., (.25, 1.), 1.)
        with self.assertRaisesRegex(ValueError, "equally spaced"):
            estimate_spot_gamma(self.model, irregular, n_paths=2, seed=0)
        with self.assertRaisesRegex(ValueError, "native gamma range"):
            estimate_spot_gamma(GBM(volatility=1e-8), self.put(4), n_paths=2, seed=0)
        for change in (dict(n_paths=1), dict(seed=-1), dict(seed=2**64), dict(method="unknown")):
            with self.assertRaises(ValueError):
                estimate_spot_gamma(self.model, self.put(4), **(dict(n_paths=2, seed=0) | change))
