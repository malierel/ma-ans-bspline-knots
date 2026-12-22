"""Free-knot quadratic B-spline least-squares fitting as a black-box optimisation problem.

Decision vector z in (a, b)^K holds K interior knot positions (any order).
For a given z:
  1. repair(z)   -> sorted interior knots inside [a+delta, b-delta] with every
                    gap (including the gaps to a and b) at least delta;
  2. build the clamped knot vector (a x (p+1), interior, b x (p+1));
  3. solve the linear least-squares problem  min_c ||B c - y||^2  with
     numpy.linalg.lstsq (SVD based, rcond set explicitly);
  4. fitness = SSE = ||B c - y||^2  (RMSE = sqrt(SSE / N) is reported as well).

Constraint handling: *repair*, used only for evaluation (the optimiser keeps its
own unrepaired vector; Baldwinian repair). Repair is a deterministic projection
onto the feasible set {a + delta <= t_1, t_{i+1} - t_i >= delta, t_K <= b - delta}:
sort, clip, a forward pass and a backward pass. The feasible set is non-empty when
(K + 1) * delta <= b - a, which the constructor checks.

Singular-matrix protection: lstsq returns the minimum-norm solution for a rank
deficient design matrix, so the SSE is always finite. Rank deficiency is counted
(self.n_rank_deficient). With delta >= 2 * (data spacing) every knot span holds at
least one data point, and in our experiments the counter is expected to stay 0.
A non-finite result (should never happen) is mapped to a large penalty value.
"""
from __future__ import annotations

import numpy as np

from .bspline import basis_matrix_fast, clamped_knot_vector

PENALTY = 1e30


def repair_knots(z, a: float, b: float, delta: float) -> np.ndarray:
    """Project knot positions onto the feasible set (sorted, inside, min gap delta)."""
    t = np.sort(np.asarray(z, dtype=float).ravel())
    K = t.size
    if K == 0:
        return t
    t = np.clip(t, a + delta, b - delta)
    # forward pass: enforce t_i >= t_{i-1} + delta
    for i in range(1, K):
        if t[i] < t[i - 1] + delta:
            t[i] = t[i - 1] + delta
    # backward pass: enforce t_i <= t_{i+1} - delta and t_K <= b - delta
    if t[-1] > b - delta:
        t[-1] = b - delta
    for i in range(K - 2, -1, -1):
        if t[i] > t[i + 1] - delta:
            t[i] = t[i + 1] - delta
    return t


class KnotProblem:
    """Black-box objective f(z) = SSE of the least-squares quadratic spline with knots z."""

    def __init__(self, x, y, K: int, a: float | None = None, b: float | None = None,
                 p: int = 2, delta: float | None = None, rcond: float = 1e-12):
        self.x = np.asarray(x, dtype=float).ravel()
        self.y = np.asarray(y, dtype=float).ravel()
        self.K = int(K)
        self.p = int(p)
        self.a = float(self.x.min() if a is None else a)
        self.b = float(self.x.max() if b is None else b)
        if delta is None:
            # two data spacings (data are equispaced in our experiments)
            delta = 2.0 * (self.b - self.a) / (self.x.size - 1)
        self.delta = float(delta)
        if (self.K + 1) * self.delta > (self.b - self.a):
            raise ValueError("infeasible: (K+1)*delta > b-a")
        self.rcond = rcond
        self.n_rank_deficient = 0
        self.dim = self.K
        # search box for the optimisers
        self.lower = np.full(self.K, self.a)
        self.upper = np.full(self.K, self.b)

    @property
    def bounds(self):
        return np.vstack([self.lower, self.upper]).T  # (K, 2)

    def repair(self, z) -> np.ndarray:
        return repair_knots(z, self.a, self.b, self.delta)

    def fit(self, z):
        """Return (interior knots, full knot vector, coefficients, SSE, rank)."""
        knots = self.repair(z)
        t = clamped_knot_vector(knots, self.a, self.b, self.p)
        B = basis_matrix_fast(self.x, t, self.p)
        coef, _, rank, _ = np.linalg.lstsq(B, self.y, rcond=self.rcond)
        r = B @ coef - self.y
        sse = float(r @ r)
        return knots, t, coef, sse, int(rank)

    def __call__(self, z) -> float:
        _, t, _, sse, rank = self.fit(z)
        if rank < t.size - self.p - 1:
            self.n_rank_deficient += 1
        if not np.isfinite(sse):
            return PENALTY
        return sse

    def rmse(self, sse: float) -> float:
        return float(np.sqrt(sse / self.x.size))

    def information_criteria(self, sse: float, K: int | None = None) -> dict:
        """AIC and BIC under a Gaussian error model.

        Number of free parameters: (K + p + 1) control coefficients + K knots.
        AIC = N ln(SSE/N) + 2 q,  BIC = N ln(SSE/N) + q ln N.
        """
        K = self.K if K is None else K
        n = self.x.size
        q = (K + self.p + 1) + K
        ll = n * np.log(sse / n)
        return {"AIC": float(ll + 2 * q), "BIC": float(ll + q * np.log(n)), "q": q}
