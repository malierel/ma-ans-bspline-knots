"""Differential Evolution, DE/rand/1/bin (Storn & Price, 1997).

  mutation   : v = x_r1 + F (x_r2 - x_r3), r1, r2, r3 distinct and != i
  crossover  : u_j = v_j if rand_j <= CR or j == j_rand else x_ij
  selection  : x_i <- u if f(u) <= f(x_i)
Replacement is generational (the new population is formed after all NP trials).
Trial vectors outside the box are clipped (same rule as all algorithms).
Defaults: NP = 40 (same total population as MA), F = 0.5, CR = 0.9.
"""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, Evaluator, as_bounds, clip

DEFAULTS = dict(n_pop=40, F=0.5, CR=0.9)


def optimize(f, bounds, max_nfe, seed, trace_every=50, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    lo, hi = as_bounds(bounds)
    D = lo.size
    NP = int(p["n_pop"])
    ev = Evaluator(f, max_nfe, trace_every)
    try:
        x = lo + rng.random((NP, D)) * (hi - lo)
        fx = np.array([ev(xi) for xi in x])
        while True:
            x_new, f_new = x.copy(), fx.copy()   # generational replacement
            for i in range(NP):
                cand = rng.choice(NP - 1, size=3, replace=False)
                cand[cand >= i] += 1
                r1, r2, r3 = cand
                v = x[r1] + p["F"] * (x[r2] - x[r3])
                mask = rng.random(D) <= p["CR"]
                mask[rng.integers(D)] = True
                u = clip(np.where(mask, v, x[i]), lo, hi)
                fu = ev(u)
                if fu <= fx[i]:
                    x_new[i], f_new[i] = u, fu
            x, fx = x_new, f_new
    except BudgetExhausted:
        pass
    return ev.result(algorithm="DE", params=p)
