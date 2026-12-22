"""B-spline basis functions written from scratch (Cox--de Boor recursion).

Only numpy is used here. The implementation is checked against
scipy.interpolate.BSpline in tests/test_bspline.py.

Notation
--------
p        : degree (p = 2 for quadratic splines)
t        : non-decreasing knot vector, length m + 1
n_basis  : m - p  (number of B-spline basis functions)
N_{i,p}  : i-th basis function of degree p, i = 0..n_basis-1

Cox--de Boor recursion:
    N_{i,0}(x) = 1 if t_i <= x < t_{i+1} else 0
    N_{i,k}(x) = (x - t_i)/(t_{i+k} - t_i) N_{i,k-1}(x)
               + (t_{i+k+1} - x)/(t_{i+k+1} - t_{i+1}) N_{i+1,k-1}(x)
with the convention 0/0 = 0.

The half-open intervals leave the right end point b uncovered. For a clamped
knot vector we close the last non-empty interval, so that the basis sums to one
on the whole closed interval [a, b].
"""
from __future__ import annotations

import numpy as np


def clamped_knot_vector(interior, a: float, b: float, p: int = 2) -> np.ndarray:
    """Open (clamped) knot vector: a repeated p+1 times, interior knots, b repeated p+1 times."""
    interior = np.sort(np.asarray(interior, dtype=float).ravel())
    return np.concatenate([np.full(p + 1, a), interior, np.full(p + 1, b)])


def basis_matrix(x, t, p: int = 2) -> np.ndarray:
    """Collocation (design) matrix B with B[j, i] = N_{i,p}(x_j).

    Vectorised Cox--de Boor recursion over all data points at once.
    Shape: (len(x), len(t) - p - 1).
    """
    x = np.asarray(x, dtype=float).ravel()
    t = np.asarray(t, dtype=float).ravel()
    m = t.size - 1
    n_basis = m - p
    if n_basis < 1:
        raise ValueError("knot vector too short for the requested degree")

    # degree 0: indicator of the half-open interval [t_i, t_{i+1})
    left = t[:-1][None, :]
    right = t[1:][None, :]
    N = ((x[:, None] >= left) & (x[:, None] < right)).astype(float)  # (n_x, m)

    # close the last non-empty interval at the right end point
    nonempty = np.nonzero(t[1:] > t[:-1])[0]
    if nonempty.size:
        last = nonempty[-1]
        at_end = x == t[last + 1]
        N[at_end, :] = 0.0
        N[at_end, last] = 1.0

    for k in range(1, p + 1):
        n_k = m - k  # number of basis functions of degree k
        Nk = np.zeros((x.size, n_k))
        for i in range(n_k):
            d1 = t[i + k] - t[i]
            d2 = t[i + k + 1] - t[i + 1]
            term = 0.0
            if d1 > 0.0:
                term = term + (x - t[i]) / d1 * N[:, i]
            if d2 > 0.0:
                term = term + (t[i + k + 1] - x) / d2 * N[:, i + 1]
            Nk[:, i] = term
        N = Nk
    return N  # (n_x, n_basis)


def basis_matrix_fast(x, t, p: int = 2) -> np.ndarray:
    """Same matrix as basis_matrix, computed only for the p+1 non-zero functions per point.

    This is the triangular form of the Cox--de Boor recursion (Piegl & Tiller,
    "The NURBS Book", Algorithm A2.2), vectorised over x. Requires a clamped knot
    vector with t[0] = ... = t[p] = a and t[-p-1] = ... = t[-1] = b, a <= x <= b.
    """
    x = np.asarray(x, dtype=float).ravel()
    t = np.asarray(t, dtype=float).ravel()
    n_basis = t.size - p - 1
    # knot span index s with t[s] <= x < t[s+1], p <= s <= n_basis-1
    s = np.searchsorted(t, x, side="right") - 1
    s = np.clip(s, p, n_basis - 1)
    nx = x.size
    Nloc = np.zeros((nx, p + 1))
    Nloc[:, 0] = 1.0
    left = np.zeros((nx, p + 1))
    right = np.zeros((nx, p + 1))
    for j in range(1, p + 1):
        left[:, j] = x - t[s + 1 - j]
        right[:, j] = t[s + j] - x
        saved = np.zeros(nx)
        for r in range(j):
            den = right[:, r + 1] + left[:, j - r]
            with np.errstate(divide="ignore", invalid="ignore"):
                temp = np.where(den > 0.0, Nloc[:, r] / den, 0.0)
            Nloc[:, r] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        Nloc[:, j] = saved
    B = np.zeros((nx, n_basis))
    cols = (s - p)[:, None] + np.arange(p + 1)[None, :]
    B[np.arange(nx)[:, None], cols] = Nloc
    return B


def evaluate(x, t, coef, p: int = 2) -> np.ndarray:
    """Evaluate the spline s(x) = sum_i coef_i N_{i,p}(x)."""
    return basis_matrix(x, t, p) @ np.asarray(coef, dtype=float)
