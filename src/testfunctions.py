"""Univariate test functions and noisy data sets.

All five functions are OUR OWN definitions on [0, 1]. The standard benchmark
functions of Yoshimoto et al. (2003) and Galvez & Iglesias (2011, 2015) could not
be checked against the original papers (closed access), so none of the functions
below is presented as taken from them.

Each data set: N equispaced points x_j in [0, 1], y_j = f(x_j) + e_j,
e_j ~ N(0, sigma_noise^2), sigma_noise = noise_ratio * (max f - min f) on the grid.
The noise realisation is fixed by a per-function data seed, so every algorithm
and every run sees exactly the same data; only the optimiser seed changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bspline import clamped_knot_vector, evaluate

# ---------------------------------------------------------------- functions

def f_smooth(x):
    """F1, smooth: Runge-type bump 1 / (1 + 25 (2x - 1)^2)."""
    return 1.0 / (1.0 + 25.0 * (2.0 * x - 1.0) ** 2)


def f_kink(x):
    """F2, sharp peak with a derivative jump (kink) at x = 0.4: exp(-5 |x - 0.4|)
    plus a slope change at x = 0.75."""
    return np.exp(-5.0 * np.abs(x - 0.4)) + 0.8 * np.maximum(0.0, x - 0.75)


def f_jump(x):
    """F3, discontinuous: sin(2 pi x) with a unit jump at x = 0.6."""
    return np.sin(2.0 * np.pi * x) + (x >= 0.6).astype(float)


def f_chirp(x):
    """F4, fast oscillation with increasing frequency (chirp): sin(6 pi x^2)."""
    return np.sin(6.0 * np.pi * x ** 2)


def f_tuning(x):
    """F0, used ONLY for parameter tuning (never in the reported comparison):
    a narrow Gaussian bump, a smooth step and a linear trend."""
    return (0.6 * np.exp(-((x - 0.3) / 0.05) ** 2) + 0.4 * np.tanh(20.0 * (x - 0.7))
            + 0.3 * x)


SYN_KNOTS = np.array([0.15, 0.35, 0.60, 0.80])
SYN_COEF = np.array([0.0, 1.2, -0.4, 0.9, 0.2, 1.0, 0.1])


def f_spline(x):
    """F5, quadratic B-spline with known interior knots SYN_KNOTS and
    control coefficients SYN_COEF (clamped knot vector on [0, 1])."""
    t = clamped_knot_vector(SYN_KNOTS, 0.0, 1.0, 2)
    return evaluate(np.asarray(x, dtype=float), t, SYN_COEF, 2)


# ---------------------------------------------------------------- data sets

@dataclass
class TestCase:
    name: str
    label: str
    func: callable
    K: int
    N: int = 200
    noise_ratio: float = 0.05
    data_seed: int = 0
    true_knots: np.ndarray | None = None
    features: str = ""
    x: np.ndarray = field(init=False, repr=False)
    y: np.ndarray = field(init=False, repr=False)
    f_true: np.ndarray = field(init=False, repr=False)
    sigma: float = field(init=False)

    def __post_init__(self):
        self.x = np.linspace(0.0, 1.0, self.N)
        self.f_true = self.func(self.x)
        self.sigma = float(self.noise_ratio * (self.f_true.max() - self.f_true.min()))
        rng = np.random.default_rng(self.data_seed)
        self.y = self.f_true + rng.normal(0.0, self.sigma, self.N)


def get_tuning_case(N: int = 200, noise_ratio: float = 0.05) -> TestCase:
    return TestCase("F0", "tuning function", f_tuning, K=8, N=N, noise_ratio=noise_ratio,
                    data_seed=100, features="bump + smooth step + trend (tuning only)")


def get_test_cases(N: int = 200, noise_ratio: float = 0.05) -> list[TestCase]:
    return [
        TestCase("F1", "smooth (Runge-type)", f_smooth, K=6, N=N, noise_ratio=noise_ratio,
                 data_seed=101, features="smooth, curvature concentrated at x = 0.5"),
        TestCase("F2", "kink", f_kink, K=6, N=N, noise_ratio=noise_ratio,
                 data_seed=102, features="derivative jumps at x = 0.4 and x = 0.75"),
        TestCase("F3", "discontinuous", f_jump, K=6, N=N, noise_ratio=noise_ratio,
                 data_seed=103, features="unit jump at x = 0.6"),
        TestCase("F4", "chirp", f_chirp, K=12, N=N, noise_ratio=noise_ratio,
                 data_seed=104, features="oscillation frequency grows with x"),
        TestCase("F5", "synthetic spline", f_spline, K=4, N=N, noise_ratio=noise_ratio,
                 data_seed=105, true_knots=SYN_KNOTS.copy(),
                 features="exact quadratic spline, true knots known"),
    ]
