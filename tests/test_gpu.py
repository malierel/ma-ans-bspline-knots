"""GPU objective against the NumPy code (skipped without CuPy or an NVIDIA GPU)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.problem import KnotProblem  # noqa: E402
from src.testfunctions import get_test_cases  # noqa: E402

try:
    from src.gpu.runner import device_name, eval_batch, run_batch
    device_name()
    GPU = True
except Exception:
    GPU = False


@unittest.skipUnless(GPU, "no GPU")
class TestGPU(unittest.TestCase):
    def test_objective(self):
        rng = np.random.default_rng(0)
        for c in get_test_cases():
            prob = KnotProblem(c.x, c.y, c.K)
            Z = rng.random((600, c.K))
            Z[200:400] = np.clip(0.5 + 0.02 * rng.standard_normal((200, c.K)), 0, 1)   # clustered
            Z[400:] = np.round(Z[400:])                                                # on the bounds
            np.testing.assert_allclose(eval_batch(Z, c.x, c.y), [prob(z) for z in Z], rtol=1e-12)

    def test_budget_and_bounds(self):
        c = get_test_cases()[0]
        for alg, p in [("MA", {}), ("ANS", {"n_rule": "full"}), ("PSO", {}), ("DE", {})]:
            f, x, nfe = run_batch(alg, c.x, c.y[None, :], np.zeros(8, int), c.K, 1234, np.arange(8), p)
            self.assertTrue((nfe == 1234).all())
            self.assertTrue(((x >= 0) & (x <= 1)).all())
            prob = KnotProblem(c.x, c.y, c.K)
            np.testing.assert_allclose(f, [prob(v[:c.K]) for v in x], rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
