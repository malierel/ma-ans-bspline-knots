"""Checks for the test functions and data sets."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.problem import KnotProblem  # noqa: E402
from src.testfunctions import SYN_KNOTS, f_spline, get_test_cases  # noqa: E402


class TestCases(unittest.TestCase):
    def test_reproducible_data(self):
        a, b = get_test_cases(), get_test_cases()
        for ca, cb in zip(a, b):
            np.testing.assert_array_equal(ca.y, cb.y)

    def test_feasible(self):
        for c in get_test_cases():
            KnotProblem(c.x, c.y, c.K)  # raises if (K+1) delta > b - a

    def test_synthetic_true_knots_exact_without_noise(self):
        x = np.linspace(0, 1, 200)
        prob = KnotProblem(x, f_spline(x), K=4)
        self.assertLess(prob(SYN_KNOTS), 1e-20)

    def test_synthetic_true_knots_near_noise_floor(self):
        c = get_test_cases()[4]
        prob = KnotProblem(c.x, c.y, c.K)
        sse_true = prob(c.true_knots)
        # E[SSE at true knots] = (N - #coef) sigma^2 ; allow wide margin
        expected = (c.N - (c.K + 3)) * c.sigma ** 2
        self.assertLess(abs(sse_true - expected) / expected, 0.3)
        # uniform knots must be clearly worse
        self.assertGreater(prob(np.linspace(0, 1, c.K + 2)[1:-1]), 1.2 * sse_true)


if __name__ == "__main__":
    unittest.main(verbosity=2)
