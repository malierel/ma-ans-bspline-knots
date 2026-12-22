"""Checks for the hand-written Cox--de Boor basis and the knot problem.

Run:  python -m unittest discover -s tests -v   (from the project root)
"""
import os
import sys
import unittest

import numpy as np
from scipy.interpolate import BSpline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.bspline import basis_matrix, basis_matrix_fast, clamped_knot_vector, evaluate  # noqa: E402
from src.problem import KnotProblem, repair_knots  # noqa: E402


class TestBasis(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)

    def _random_knots(self, K, a=0.0, b=1.0):
        return clamped_knot_vector(np.sort(self.rng.uniform(a, b, K)), a, b, 2)

    def test_against_scipy_design_matrix(self):
        x = np.linspace(0.0, 1.0, 501)
        for K in [0, 1, 3, 7, 15]:
            for _ in range(20):
                t = self._random_knots(K)
                B = basis_matrix(x, t, 2)
                Bs = BSpline.design_matrix(x, t, 2).toarray()
                np.testing.assert_allclose(B, Bs, atol=1e-12)

    def test_against_scipy_evaluation_other_interval(self):
        a, b = -2.5, 4.0
        x = np.linspace(a, b, 333)
        for K in [2, 5, 9]:
            for _ in range(20):
                t = self._random_knots(K, a, b)
                c = self.rng.normal(size=t.size - 3)
                np.testing.assert_allclose(evaluate(x, t, c, 2),
                                           BSpline(t, c, 2, extrapolate=False)(x),
                                           atol=1e-11)

    def test_higher_degrees(self):
        x = np.linspace(0.0, 1.0, 201)
        for p in [0, 1, 3]:
            t = clamped_knot_vector(np.sort(self.rng.uniform(0, 1, 6)), 0.0, 1.0, p)
            np.testing.assert_allclose(basis_matrix(x, t, p),
                                       BSpline.design_matrix(x, t, p).toarray(), atol=1e-12)

    def test_fast_matches_reference_and_scipy(self):
        x = np.concatenate([np.linspace(0.0, 1.0, 777), [0.0, 1.0, 0.5]])
        for K in [0, 1, 4, 10, 25]:
            for _ in range(30):
                t = self._random_knots(K)
                F = basis_matrix_fast(x, t, 2)
                np.testing.assert_allclose(F, basis_matrix(x, t, 2), atol=1e-12)
                np.testing.assert_allclose(F, BSpline.design_matrix(x, t, 2).toarray(), atol=1e-12)
        # data points exactly on interior knots and a double knot
        t = clamped_knot_vector([0.25, 0.5, 0.5, 0.75], 0.0, 1.0, 2)
        x = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 0.1, 0.6])
        np.testing.assert_allclose(basis_matrix_fast(x, t, 2),
                                   BSpline.design_matrix(x, t, 2).toarray(), atol=1e-12)

    def test_partition_of_unity_and_nonnegativity(self):
        x = np.linspace(0.0, 1.0, 1001)
        t = self._random_knots(8)
        B = basis_matrix(x, t, 2)
        np.testing.assert_allclose(B.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue((B >= -1e-15).all())

    def test_double_knot(self):
        # coincident interior knot: C^0 continuity, still must match scipy
        x = np.linspace(0.0, 1.0, 401)
        t = clamped_knot_vector([0.3, 0.5, 0.5, 0.8], 0.0, 1.0, 2)
        np.testing.assert_allclose(basis_matrix(x, t, 2),
                                   BSpline.design_matrix(x, t, 2).toarray(), atol=1e-12)


class TestProblem(unittest.TestCase):
    def test_repair_feasibility(self):
        rng = np.random.default_rng(0)
        a, b, d = 0.0, 1.0, 0.02
        for _ in range(2000):
            K = rng.integers(1, 20)
            z = rng.uniform(a - 0.2, b + 0.2, K)
            # make clusters on purpose
            z[: K // 2] = z[0]
            t = repair_knots(z, a, b, d)
            self.assertTrue(np.all(np.diff(np.concatenate([[a], t, [b]])) >= d - 1e-12))

    def test_repair_keeps_feasible_points(self):
        z = np.array([0.7, 0.2, 0.45])
        np.testing.assert_allclose(repair_knots(z, 0.0, 1.0, 0.01), np.sort(z))

    def test_exact_recovery_noise_free(self):
        # data generated from a quadratic spline with known knots -> SSE ~ 0 at those knots
        a, b = 0.0, 1.0
        true = np.array([0.2, 0.45, 0.7])
        t = clamped_knot_vector(true, a, b, 2)
        c = np.array([0.0, 1.0, -0.5, 2.0, 0.3, 1.0])
        x = np.linspace(a, b, 200)
        y = evaluate(x, t, c)
        prob = KnotProblem(x, y, K=3)
        self.assertLess(prob(true), 1e-20)
        self.assertGreater(prob(np.array([0.3, 0.5, 0.6])), 1e-4)
        self.assertEqual(prob.n_rank_deficient, 0)

    def test_permutation_invariance(self):
        x = np.linspace(0, 1, 100)
        y = np.sin(6 * x)
        prob = KnotProblem(x, y, K=4)
        z = np.array([0.1, 0.8, 0.4, 0.6])
        self.assertAlmostEqual(prob(z), prob(z[::-1]), places=14)

    def test_rank_deficiency_guard(self):
        # knots in a data-free region with delta=0 -> rank deficient but finite
        x = np.concatenate([np.linspace(0, 0.3, 30), np.linspace(0.7, 1, 30)])
        y = x ** 2
        prob = KnotProblem(x, y, K=5, delta=1e-6)
        # N_3 has support [0.35, 0.6], which contains no data -> rank deficient
        v = prob(np.array([0.35, 0.4, 0.5, 0.6, 0.65]))
        self.assertTrue(np.isfinite(v))
        self.assertGreaterEqual(prob.n_rank_deficient, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
