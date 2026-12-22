"""Sanity checks of all optimisers on Sphere and Rastrigin.

Run:  python -m unittest tests.test_algorithms -v
Also: python tests/test_algorithms.py --report   (prints a small results table)
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.algorithms.registry import ALGORITHMS, resolve_params  # noqa: E402

_SEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "results", "tuning_selected.json")


def selected_params(name, D):
    """Settings chosen by the common tuning procedure (experiments/tune.py), if available."""
    import json
    sel = {}
    if os.path.exists(_SEL):
        with open(_SEL) as fh:
            sel = json.load(fh)
    return resolve_params(name, sel.get(name, {}), D)


def sphere(x):
    return float(np.sum(x ** 2))


def rastrigin(x):
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


class Counted:
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, x):
        self.n += 1
        return self.f(x)


class TestInterface(unittest.TestCase):
    def test_budget_respected_and_reproducible(self):
        b = np.array([[-5.0, 5.0]] * 5)
        for name, opt in ALGORITHMS.items():
            for budget in (1, 39, 1000, 1237):
                cf = Counted(sphere)
                r = opt(cf, b, budget, seed=7)
                self.assertEqual(cf.n, budget, name)
                self.assertEqual(r.nfe, budget, name)
                self.assertTrue(np.all(np.diff(r.trace_best) <= 0), name)
                self.assertEqual(r.trace_nfe[-1], budget)
                self.assertAlmostEqual(r.best_f, sphere(r.best_x), places=12)
            r1 = opt(sphere, b, 2000, seed=3)
            r2 = opt(sphere, b, 2000, seed=3)
            self.assertEqual(r1.best_f, r2.best_f, name)
            np.testing.assert_array_equal(r1.trace_best, r2.trace_best)

    def test_stays_in_bounds(self):
        b = np.array([[0.0, 1.0]] * 4)
        for name, opt in ALGORITHMS.items():
            seen = []
            opt(lambda x: (seen.append(x.copy()), float(np.sum((x - 2.0) ** 2)))[1], b, 3000, seed=1)
            seen = np.array(seen)
            self.assertTrue((seen >= 0).all() and (seen <= 1).all(), name)


class TestBenchmarks(unittest.TestCase):
    D, NFE, RUNS = 10, 20000, 5

    def _run(self, f, lo, hi):
        b = np.array([[lo, hi]] * self.D)
        return {name: np.array([opt(f, b, self.NFE, seed=s, **selected_params(name, self.D)).best_f
                                for s in range(self.RUNS)])
                for name, opt in ALGORITHMS.items()}

    def test_sphere(self):
        res = self._run(sphere, -100.0, 100.0)
        for name, v in res.items():
            # random search would give ~1e3 here; require clear convergence
            self.assertLess(np.median(v), 1e-2, f"{name}: {v}")

    def test_rastrigin(self):
        res = self._run(rastrigin, -5.12, 5.12)
        for name, v in res.items():
            # a random point gives ~ 100+; require a reasonable local optimum
            self.assertLess(np.median(v), 30.0, f"{name}: {v}")


def report():
    import time
    rows = []
    for fname, f, lo, hi in [("Sphere", sphere, -100, 100), ("Rastrigin", rastrigin, -5.12, 5.12)]:
        for D in (5, 10):
            b = np.array([[lo, hi]] * D)
            for name, opt in ALGORITHMS.items():
                t0 = time.perf_counter()
                v = np.array([opt(f, b, 20000, seed=s, **selected_params(name, D)).best_f
                              for s in range(10)])
                rows.append((fname, D, name, np.median(v), v.mean(), v.min(), v.max(),
                             (time.perf_counter() - t0) / 10))
    print(f"{'function':10s} {'D':>3s} {'alg':4s} {'median':>10s} {'mean':>10s} {'best':>10s} {'worst':>10s} {'s/run':>6s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:3d} {r[2]:4s} {r[3]:10.3e} {r[4]:10.3e} {r[5]:10.3e} {r[6]:10.3e} {r[7]:6.2f}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main(verbosity=2)
