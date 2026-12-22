"""Across Neighborhood Search (ANS), Wu (2016), Information Sciences 329, 597-618,
doi:10.1016/j.ins.2015.09.051 (accepted manuscript: arXiv:1401.3376v3).

Implemented exactly as Algorithm 1 of the paper:
  - population of m individuals with positions pos_i; superior solution r_i is the
    best position found by individual i so far, so c = m (Sec. 2.2, part 1);
  - each generation, for every individual i a set N of n randomly chosen
    dimensions is drawn (n = across-search degree, 1 <= n <= D);
  - Eq. (3):
        pos_id <- r_gd + G(0, sigma^2) * |r_gd - pos_id|,  d in N,
                  with r_g a randomly selected superior solution, g(d) != i
                  (a new g is drawn for every selected dimension d)
        pos_id <- r_id + G(0, sigma^2) * |r_id - pos_id|,  d not in N
  - greedy update of r_i and of the global best g.
The position pos_i is always replaced by the new sample (it is not a greedy
population); only r_i is greedy.

Verified defaults (Sec. 4.1 and Sec. 5): m = c = 20, sigma = 0.5.

Not specified in the paper; decided by us (n confirmed by the user: common tuning)
  B1  Across-search degree n: the paper states that the best n is
      problem-dependent (Table 3, Sec. 5) and gives no default for small D.
      It is a parameter here and is chosen by the common tuning procedure.
  B2  Bound handling: not mentioned in the paper; positions are clipped to the
      box, as for all other algorithms.
  B3  Initialisation: pos_i ~ U(lower, upper) (Algorithm 1: "Randomly initialize").
"""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, Evaluator, as_bounds, clip

DEFAULTS = dict(m=20, sigma=0.5, n=1)


def optimize(f, bounds, max_nfe, seed, trace_every=50, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    lo, hi = as_bounds(bounds)
    D = lo.size
    m = int(p["m"])
    n = int(min(max(int(p["n"]), 1), D))
    sigma = float(p["sigma"])
    ev = Evaluator(f, max_nfe, trace_every)
    try:
        pos = lo + rng.random((m, D)) * (hi - lo)
        R = pos.copy()
        fR = np.array([ev(v) for v in pos])
        while True:
            for i in range(m):
                new = np.empty(D)
                Nset = rng.choice(D, size=n, replace=False)
                inN = np.zeros(D, dtype=bool)
                inN[Nset] = True
                # d not in N: own superior solution, Eq. (1)
                own = ~inN
                new[own] = R[i, own] + sigma * rng.standard_normal(own.sum()) * np.abs(R[i, own] - pos[i, own])
                # d in N: random other superior solution per dimension, Eq. (2)
                others = rng.integers(0, m - 1, size=n)
                others[others >= i] += 1                 # g(d) != i
                rg = R[others, Nset]
                new[Nset] = rg + sigma * rng.standard_normal(n) * np.abs(rg - pos[i, Nset])
                pos[i] = clip(new, lo, hi)               # B2
                fi = ev(pos[i])
                if fi < fR[i]:
                    fR[i] = fi
                    R[i] = pos[i].copy()
    except BudgetExhausted:
        pass
    return ev.result(algorithm="ANS", params=p)
